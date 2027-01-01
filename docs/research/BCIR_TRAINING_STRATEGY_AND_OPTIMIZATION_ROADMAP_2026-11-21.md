# Training Strategy, Kernel Systems, and Weight-Space Optimization Roadmap (2026-11-21)

> Dated 2026-11-21, non-normative engineering roadmap. Captures concrete training-strategy,
> numerical-hygiene, native-C kernel/memory, and weight-space engineering improvements directly
> exposed by auditing all six model-training archives in
> [`Mecca-Research/Modular-AI`](https://github.com/Mecca-Research/Modular-AI)
> (`BCIR Model Training/{gp-global, wedge-next, wedge-integrated, wedge-query-qware, wedge-pr818, BCIR-50M-Study}`)
> against BCIR's production native C11 trainer ([`bcir_decoder_train.h`](../../runtime/c/bcir_decoder_train.h),
> [`bcir_tensor.h`](../../runtime/c/bcir_tensor.h), ABI 5).
>
> Companion documents:
> - Architecture build roadmap:
>   [BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md](BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md)
> - Bare-metal C LittleBit / LittleBit-2 sub-1-bit compression study (`COMP-1`):
>   [BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md](BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md)

Every slice below cites the exact measurement or raw-log anomaly that motivates it, defines its
numerical/provenance contract, and specifies a falsifiable acceptance gate.

---

## Part A. Training Strategy & Optimization Hygiene (`TRAIN-OPT-1` – `TRAIN-OPT-4`)

### `TRAIN-OPT-1`: Fix 99.78% Gradient-Clip Saturation via $\mu$P / Depth-Scaled Initialization & Per-Scale LR

**Observed defect (`BCIR-50M-Study/results/train-*.json`):**
Auditing every per-update event record across all 10 runs (`6,000` updates) reveals that **5,987 of
6,000 updates (99.78%)** hit the `grad_clip = 1.0` ceiling — including **600/600 (100%)** of every
update in `reference10m`, `wide10m`, `wide50m`, and `deep50m` (step-1 norms `10.36–18.25`, medians
`1.50–1.97`, last-50-step means `1.41–1.68`; `pilot1m` spiked to `30.42` at step 50). Two root
causes interact:
1. [`NativeDecoder.__init__`](../../bcir/hosted/models/native.py) initializes every parameter
   tensor with uniform $\mathcal{N}(0, 0.02^2)$, without residual-branch depth scaling
   ($1/\sqrt{2L}$ on `o_proj` and `down_proj`) or width scaling ($1/\sqrt{d}$). (A related omission
   appeared in `gp-global/experiment.py`, where geometric `gate_g` skipped $1/\sqrt{2L}$ scaling.)
2. All five scales ($d \in [192, 768]$, $L \in [2, 12]$) shared a single unscaled `lr = 6e-4` and
   `grad_clip = 1.0`, forcing AdamW to run almost entirely on direction-only normalized gradients
   and distorting effective step sizes across width and depth.

**Proposed engineering change:**
- Add an explicit versioned initialization policy (`init_policy = "legacy_002" | "residual_scaled" | "mup_v1"`)
  carried in the checkpoint metadata and training recipe (preserving `"legacy_002"` for exact
  regression against existing checkpoints):
  - `"residual_scaled"`: $\sigma = 1/\sqrt{d_{\text{in}}}$ for hidden projections, scaled by
    $1/\sqrt{2L}$ on residual output projections (`o_proj`, `down_proj`), embeddings at $\sigma = 0.02$.
  - `"mup_v1"` (Maximal Update Parameterization): width-scaled initialization ($\sigma \propto 1/\sqrt{d_{\text{in}}}$)
    and per-tensor LR multipliers ($\eta_{\text{hidden}} = \eta_0 \cdot (d_{\text{base}} / d)$,
    $\eta_{\text{embed/norm}} = \eta_0$) so hyperparameters tuned at `pilot1m` transfer directly to
    `wide10m` and `wide50m`.
- Add a mandatory `grad_clip_fraction` telemetry metric to every training summary JSON.

**Acceptance gate:** On paired `pilot1m` → `wide10m` → `wide50m` runs (2+ seeds), post-warmup
(step > 50) gradient-clip saturation drops from **99.8% to `< 5%`**, with strictly lower held-out
CE at matched 600-step and 6,000-step budgets and zero NaN/Inf events.

---

### `TRAIN-OPT-2`: Upstream Physical Causal Suffix Trimming & Exact Masked-Target Loss

**Observed win (`wedge-integrated/results/summary.json`):**
Physically executing only the active causal prefix `x[:, :T_active]` on variable-length batches
eliminated **41.67%** of physical positions (`921,600 → 537,600`) and delivered a **1.603×**
training speedup (`22.05 → 13.75 s`) with zero recall loss (`94.01%` at $T=1024$, `64.58%` at
$T=2048$). Production [`bcir_decoder_train.c`](../../runtime/c/bcir_decoder_train.c) currently
requires dense targets strictly in `[0, vocab)` and a single fixed `time` per plan.

**Proposed engineering change:**
- Add `BCIR_DT_TARGET_IGNORE = UINT32_MAX` support to `bcir_decoder_loss_backward` behind an
  explicit contract flag, refusing all-masked microbatches with `BCIR_DT_INVALID` before mutating
  state (preserving `wedge-integrated`'s fail-closed contract).
- Support **dynamic prefix-length binding (`active_time <= plan.spec.time`)** inside
  `bcir_decoder_run_accum` and `bcir_decoder_run_program` using the single pre-allocated max-shape
  workspace (zero reallocation), admitted **only** when the verifier certifies that every layer in
  the plan is strictly causal and free of cross-position RNG dependencies.
- Add **global-denominator microbatch loss normalization** (`sum(loss_m) / sum(supervised_m)`) so
  mixed-length / packed microbatches with unequal supervised token counts accumulate exact gradients
  instead of forcing equal supervised counts per microbatch.
- Document the exact `~3.6e-8` backward gradient shift under `BCIR_DT_CONTRACT_KBLOCK` (caused by
  K-block row re-partitioning `[448,288,288]` vs `[256,256]` in `bcir_tensor.c`) as a named
  non-bitwise execution equivalence, separate from bitwise-identical transformations.

**Acceptance gate:** Forward logits and loss match padded execution with `0.0` error; normalized
gradients match independent PyTorch AD to `< 1e-6` rel-L2 across unequal-supervision microbatches;
variable-length ordered recall reproduces `>= 1.5×` wall-time speedup on production C11.

---

### `TRAIN-OPT-3`: Multi-Stage Curricula & Compute-Proportional Token Budgets

**Observed gaps (`BCIR-50M-Study` §3, `wedge-next` §6, `wedge-query-qware` §4):**
- `BCIR-50M-Study` trained `wide50m` on only **153,600 bytes** (`0.00304` tokens/parameter — ~6,500×
  below compute-optimal) at `T = 64` (~12 words), causing `wide10m` to tie `wide50m` at `4.75×`
  lower compute.
- `wedge-integrated` / `wedge-query-qware` jumped directly from 2 pairs to 4 pairs at step 300/900,
  leaving even `attention32` stuck at `1/k` candidate-value guessing (`23.5%` on 4 pairs, `5.08%`
  swap).
- `wedge-integrated` §6 showed that a short 40-step long-context tail (`T=1024`) improved $T=2048$
  recall (`63.0% → 91.2%`), while 40 extra `T=128` steps already yielded `86.5%` at `1/8` the cost.

**Proposed engineering change:**
- Establish a **three-tier standard training budget protocol** for all future `Modular-AI` studies:
  1. *Tier S (diagnostic, 526k)*: `2,000–4,000` updates (`1M–4M` tokens), progressive `1 → 2 → 4 → 8`-pair
     KV curriculum, balanced variable lengths `{64, 128, 256}` + optional 10% `T=512/1024` tail.
  2. *Tier M (10M scaling)*: **$\ge 20\text{M}$ tokens** (`~2` tok/param) at $T \in \{256, 512\}$,
     comparing both **raw UTF-8 bytes** (and Arch-5 byte patches) and **BCIR BPE (`bcir.byte_bpe`)**.
  3. *Tier L (50M scaling)*: **$\ge 50\text{M}$–$100\text{M}$ tokens** (`1–2` tok/param) comparing
     candidates at **both equal tokens and equal wall-clock time** (exercising `ATT-CONTIG` at
     $T \ge 1024$ and `KSPLIT` weight-adjoint depth splitting!).

---

### `TRAIN-OPT-4`: Eliminate 15.6s Python-Loop Weight Initialization & Peak-RSS Doubling

**Observed defects (`BCIR-50M-Study/results/benchmark.json`, `results/weights-wide50m-*.json`):**
1. [`NativeDecoder.__init__`](../../bcir/hosted/models/native.py) populates `weights` via a pure
   Python scalar loop (`rng.gauss(0.0, 0.02)`), taking **15.62 s** on `wide50m` (`14.97 s` on
   `deep50m`, `3.02 s` on `reference10m`) — equal to **27 full 50M training steps** — even when
   the caller immediately restores a saved checkpoint!
2. During `weight_space.py` evaluation, cloning full 50M weights plus buffering full test logit
   tensors (`64 × 4 × 64 × 260 × 4 B`) doubled process peak RSS from **`1,061 MiB` → `2,181 MiB`**.

**Proposed engineering change:**
- Add `init="skip"` and a validated `NativeDecoder.from_checkpoint(path, ...)` constructor that
  allocates zeroed/uninitialized native arenas and loads verified `.npz` arrays directly into the
  C buffer (while preserving bit-exact legacy Python RNG initialization under `init="legacy"`).
- Add a deterministic C11 Philox/SplitMix64 Box-Muller initializer (`bcir_decoder_init_weights`)
  for new `"residual_scaled"` / `"mup_v1"` recipes — cutting fresh 50M initialization from
  **15.6 s to `< 50 ms`** (>300× speedup) with exact cross-platform reproducibility.
- Stream per-batch KL / top-1 / CE reference comparisons in `weight_space` evaluation harnesses
  instead of materializing whole-test-set logit arrays in RAM.

---

## Part B. Native C Kernel, Memory & Hardware-Efficiency Optimizations (`TRAIN-OPT-5` – `TRAIN-OPT-10`)

### `TRAIN-OPT-5`: Online-Softmax IO-Aware Tiled Training Attention (`BCIR-FlashAttn-CPU`)

**Observed gap (flagged in all 5 `wedge-*` reports & `BCIR_GEOMETRIC_HEAD_REVIEW_2026-10-19.md`):**
BCIR's `INFER-ATTN` (`BCIR_TENSOR_ATTENTION_SCRATCH` in [`bcir_tensor.h`](../../runtime/c/bcir_tensor.h))
already runs inference attention in cache-resident row strips without storing the $B H T^2$
probability matrix. During **training backward**, however, `bcir_decoder_train.c` still materializes
the full $B H T^2$ probability tensor `p` (`78.5 MiB` at 526k B1/T1024; `322 MiB` at 526k B4/T1024;
`6.0 GiB` at 50M B4/T2048). Every comparison between linear/wedge mixers and native attention is
currently confounded by this missing baseline.

**Proposed engineering change:**
- Add `BCIR_TENSOR_ATTENTION_TILED` (and `BCIR_DT_CONTRACT_ATTN_TILED`):
  - **Forward**: tile Q in blocks of $B_r = 32$ and K/V in blocks of $B_c = 64$ using online safe
    softmax (FlashAttention-2 rescaling order, strictly ascending key blocks so every output element
    is deterministic across thread counts!). Store ONLY the $O(B H T)$ log-sum-exp vector `lse`
    (FP64 or FP32) instead of the $O(B H T^2)$ probability matrix `p`.
  - **Backward**: recompute each $(B_r, B_c)$ score/probability tile in L1/L2 workspace using `lse`
    and $D_i = \sum_d dY_{i,d} O_{i,d}$, accumulating `dQ`, `dK`, `dV` in deterministic block order
    using BCIR's `ATTN-FMA` or `BF16-ATTN` tile kernels.
- **Expected impact:** Cuts 526k `attention` B1/T1024 arena from **`78.53 MiB` → `~18–20 MiB`**
  (eliminating the 32 MiB accumulation confound on `attention32`!) and cuts `wide50m` B4/T2048
  attention probability storage from **`6.00 GiB` → `3.0 MiB`** (`lse` only — **2,000×** smaller!).

**Acceptance gate:** Forward/backward agrees with reference FP64 attention to `< 1e-6` rel-L2, is
bitwise identical across 1..N threads, fits `attention` B4/T256 and B4/T512 inside 32 MiB without
microbatch accumulation, and matches or beats stored `P-BANDS` speed for $T \ge 512$.

---

### `TRAIN-OPT-6`: Native `AVX512_BF16` (`VDPBF16PS`) GEMM Contract for Non-AMX Hosts

**Observed defect (`wedge-pr818/results/paired-timing.json`, `vendor-new/bcir_tensor.c:1312-1352`):**
On AMD EPYC 9V74 (Zen 4, which has `AVX512_BF16` hardware instructions but no Intel AMX),
`BCIR_DT_CONTRACT_BF16` (contract 26) runs **0.877× slower** than FP32 `kblock` on `query_full`
(`30.95 vs 28.48 ms`) and **0.960×** on `attention`. That happens because `NDT-BF16` is pinned
bit-for-bit to Intel AMX `TDPBF16PS` (separate even/odd accumulators + MXCSR DAZ/FTZ flush), forcing
non-AMX CPUs onto FP32 FMA emulation instead of hardware `VDPBF16PS`.

**Proposed engineering change:**
- Keep `BCIR_DT_CONTRACT_BF16` unchanged for bit-exact Intel AMX reproducibility.
- Introduce an explicitly distinct, named arithmetic contract **`BCIR_DT_CONTRACT_BF16_VDP`**:
  - Defined mathematically by the IEEE-754 pair-dot accumulation semantics of x86 `VDPBF16PS` /
    ARMv8.6 `BFMMLA` (paired BF16-to-FP32 dot product summed directly onto the accumulator in
    32-depth blocks, with a bit-identical portable C reference!).
  - Unlocks native 2× BF16 vector throughput on AMD EPYC (Zen 4/5) and Intel Cooper/Sapphire/Granite
    Rapids non-AMX paths without silently breaking `NDT-BF16` checkpoint identity.

**Acceptance gate:** Bitwise identity between portable C and `VDPBF16PS` AVX-512-BF16 instances
across edge-case fuzzing; paired AB/BA speedup **$> 1.35\times$** over FP32 `kblock` on AMD EPYC
9V74 with matched held-out language and recall quality.

---

### `TRAIN-OPT-7`: Persistent Optimizer-State Compression (`16 B/param → 6–8 B/param`)

**Observed bottleneck (`BCIR-50M-Study` §3, `results/benchmark.json`):**
At `wide50m` (`50.54M` params), `771.25 MiB` out of `877.52 MiB` (**87.9%**) is the four persistent
FP32 arrays (`weights`, `gradients`, `moment1`, `moment2` = `16 B/param`). Activation recomputation
(`REMAT`) can only reclaim a fraction of the remaining `106.27 MiB`. On an 8 GiB CPU/edge host,
scaling to 150M–300M parameters is blocked entirely by persistent AdamW state, not activations.

**Proposed engineering change (two selectable, named optimizer contracts):**
1. **Blockwise Q8 AdamW Moments (`BCIR_DT_OPT_Q8_MOMENTS`)**: Keep FP32 master weights (`4 B/p`)
   and FP32/BF16 gradients (`2–4 B/p`), but store `moment1` (signed int8) and `moment2` (unsigned
   int8 / dynamic-exponent log-scale) in fixed 256-element blocks with FP32 block scales — dropping
   persistent state from **`16 B/param` → `8.06 B/param`** (or `6.06 B/param` with BF16 gradient
   buffer), saving **~385–480 MiB** at 50M and enabling **~150M–200M** parameter training inside a
   2 GiB native buffer budget!
2. **Row/Column-Factored Second Moment (`BCIR_DT_OPT_ADAFACTOR`)**: Factor $m_2 \in \mathbb{R}^{m\times n}$
   into row/column vectors $r \in \mathbb{R}^m, c \in \mathbb{R}^n$ (`~8.02 B/param` with FP32
   weights + grads + `m1`, zero quantization noise, trivial deterministic C11 reduction).

**Acceptance gate:** Matched 3-seed training on `wide10m` and `wide50m` within `<= 0.005` nats of
FP32 AdamW at equal token budget, bit-exact across thread counts and checkpoint resume, and
verified `<= 55%` persistent buffer footprint.

---

### `TRAIN-OPT-8`: Complete `PX-3b` Dispatch Coverage, Multi-Thread Scaling & Calibration Discipline

**Observed gaps (`BCIR-50M-Study/results/dispatch-*.json`, `wedge-integrated/results/calibration.json`,
`wedge-pr818/results/paired-timing.json`):**
- `BCIR-50M-Study` proved `PX-3b` per-job clock probing (`BCIR_DT_TIME_PROBE`) works cleanly at 50M
  with `run_program` parity, but only probed 1 site family (`dispatch:down.fwd`) at 2 threads.
- `wedge-integrated`'s unguarded 3-rep median selector cost `30.85 s` and misranked plans on a noisy
  VM; `wedge-pr818` showed `MADV_HUGEPAGE` slowed T512 (`0.959×`) despite verified `63 MiB` THP.
- `wedge-next` showed scalar custom-mixer kernels and batch-only scans scaled only `1.21×` from 1T
  to 4T at `B=1`.

**Proposed engineering change:**
- Extend 50M dispatch calibration to all `DISPATCH_KINDS` (`qkv`, `o`, `gateup`, `down`, `attention`,
  and backward VJPs) across `threads = {2, 4, 8}`, keeping BCIR's `native_choose.py` 95% Student-$t$
  interval acceptance rule (never adopting an alternative whose CI crosses `256 = 1.0×`).
- Charge calibration wall time against an explicit amortization threshold (skipping autotuning for
  short runs where calibration exceeds 10% of total training time, falling back to the declared
  deterministic heuristic).
- Make `MADV_HUGEPAGE` opt-in / profile-gated rather than unconditional for medium working sets
  (`< 128 MiB`) where separate aligned mappings outperform a single THP slab on EPYC.
- Require every new custom mixer kernel under `MIXER-EXT` to parallelize over `(B, H)` (or chunks)
  and use AVX2/AVX-512 SIMD kernels for nonlinear gates/scans rather than scalar loops.

---

### `TRAIN-OPT-9`: Per-Lifetime Dirty-Writeback HAM Modeling & Tighter BF16 Panel Alias Proofs

**Observed gaps (`wedge-next/results/ham.json`, `wedge-pr818/results/buffer-inventory.json`):**
- `wedge-next`'s HAM proof-of-concept modeled an entire model working set as one read-only resource
  (`-77.7%` transfers at 64 MiB bank), ignoring dirty gradient/moment writebacks and per-layer
  activation streaming.
- `wedge-pr818` disabled `BF16-PANELS` (`BCIR_DT_NO_PANELS=1`) on compact rematerialized layouts
  because `ff_remat` cross-aliases `dg`/`up` and `du`/`gate`, which was only verified for
  elementwise FP32 writers.

**Proposed engineering change:**
- Split HAM training plans into distinct read-only (`weights`, `rope_table`), write-once/consume
  (`layer_cache[l]`), and read-modify-write (`gradients`, `moment1`, `moment2`) resources so HAM
  accurately prices `REMAT` recomputation against dirty host-RAM / CXL / HBM transfer cost in
  BCIR's 12D cost vector.
- Add an alias-safe BF16 panel layout for `REMAT` layers (staging panel tiles in `workspace` or
  disjoint scratch offsets proven by `place_by_lifetime`) and qualify `BF16-PANELS` under `REMAT`
  with red-zone + UBSan parity gates.

---

### `TRAIN-OPT-10`: Split-Repository Training Data & Provenance Architecture (`Mecca-Research/Modular-AI`)

**Operational principle:**
Keep `Binary-Correspondence-Intermediate-Representation` lean (operational compiler, MLIR dialect,
native C/C++ runtime, verification gates, and compact engineering records) while hosting heavy
training archives, multi-seed `.npz` checkpoints, raw per-step logs, and training datasets in
[`Mecca-Research/Modular-AI`](https://github.com/Mecca-Research/Modular-AI) under
`BCIR Model Training/`.

**Standard archive contract for every future training study uploaded to `Modular-AI`:**
1. Frozen `protocol.json` (plus any pre-test `extension-protocol.json`) hashed before training begins.
2. Zero-pickle numeric checkpoint storage (`np.savez` / `allow_pickle=False`), split into separate
   `*_weights.zip` and `*_optimizer.zip` archives above 200 MB with a standalone `restore_checkpoint.py`
   round-trip verifier (adopting `BCIR-50M-Study`'s proven delivery format).
3. `SOURCE_MANIFEST.json`, `results/host.json`, `results/build.json`, `results/data.json`, and
   `results/final-audit.json` pinning exact BCIR commit SHA, C source hashes, dataset SHA-256, and
   hardware/toolchain status.
4. Active BCIR docs reference `Modular-AI` archive names + commit/manifest hashes rather than
   copying `.npz` binaries or frozen study trees into `BCIR`.

---

## Part C. Formalizing Weight-Space Engineering & Circuit Compilation (`WSP-1` – `WSP-4`)

`BCIR-50M-Study` §5 separated four mechanisms that are routinely conflated under "weight-space
programming": exact circuit compilation (Exp A: `65,536/65,536`), blind structural fault repair
(Exp B: `≤ 5.5e-7` nats, `0` false positives), functional gauge permutation + moment transport
(Exp C: `≤ 1.05e-5` logit drift), and clean-model weight-only SVD deflation (Exp D: `0/4` test
improvements). BCIR should formalize the useful primitives behind strict provenance laws without
overclaiming weight-only pretraining:

### `WSP-1`: Versioned `WeightPatch` Provenance Contract
Define a structured, zero-pickle transformation record (JSON + optional DER envelope via
`bcir/asn1/`) for any post-hoc weight modification:
- **Identity**: `base_checkpoint_sha256`, `bcir_commit`, `numerical_contract`, `patch_kind`
  (`"structural_repair" | "gauge_permutation" | "low_rank_edit" | "circuit_graft"`).
- **Target & Representation**: exact tensor names, axis correspondence (e.g., coupled
  `gate_proj[row] / up_proj[row] / down_proj[col]`), changed coordinate count, and either exact
  sparse replacement values or compact low-rank factors `(u, v, alpha)`.
- **Optimizer-State Policy (mandatory, from Exp C)**:
  - `"transport"`: permitted **only** for mathematically proven gauge-preserving transforms with
    explicit moment permutation/transform rules verified against a 1-step unpermuted reference.
  - `"inference_only"` or `"reset_moments"`: required for all non-gauge edits (Exp B / Exp D),
    refusing silent continuation with stale Adam moments.
- **Verification & Rollback**: selection split hash & forward-pass compute budget, held-out CE
  delta, KL divergence from base distribution, top-1 flip rate, and inverse/rollback hash.

### `WSP-2`: Zero-Inference Structural Weight-Health Sentinel
Generalize `BCIR-50M-Study` Exp B into an optional, low-overhead diagnostic check
(`bcir.hosted.models.weight_health`) runnable on saved checkpoints or periodic training hooks
(`1–41 ms` at 10M–50M, zero forward passes):
- Flags extreme column/row norm outliers (`> 8× median`), dead SwiGLU columns, NaN/Inf/subnormal
  contamination, and broken tied-embedding symmetry.
- Explicitly positioned as a **telemetry & suspect-tensor recovery diagnostic** — never a
  replacement for SHA-256 checkpoint integrity verification (when a trusted backup exists) and never
  claiming semantic error correction.

### `WSP-3`: Activation-Guided Behavioral Edit Discipline (Avoiding Exp D's Overfitting Trap)
`BCIR-50M-Study` Exp D proved that weight-only spectral deflation selected on 8 validation batches
(2,048 tokens) overfits validation (`3/4` selected $\alpha=0.3$, `0/4` improved test CE) while
perturbing 99.999% of matrix coordinates. Any future clean-model or behavioral weight-editing
proposal in BCIR must enforce:
1. **Measured behavioral diagnosis first** (activation-space / residual-stream probe on a concrete
   measured failure mode such as repetition loops or factual recall failure, not blind weight SVD).
2. **Adequate selection split + untouched holdout** ($\ge 16\text{k}$ selection tokens, separate
   held-out test and general-language collateral KL ceiling $\le 10^{-3}$).
3. **Matched-norm random control AND compute-matched SGD/LoRA control** reported side by side.

### `WSP-4`: Verified Neural Circuit Compilation & Symbolic Routing Bridge
`BCIR-50M-Study` Exp A demonstrated that a compiled 50-parameter `3→8→2` ReLU full adder achieves
`65,536/65,536` exact 8-bit arithmetic whereas 1/3 identical Adam controls collapsed to `10.01%`.
Combined with `wedge-integrated`'s 68-byte C exact KV registry (`1,568/1,568`), this reinforces
[`training/SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md) §2.6 (`SLM-6`):
- Route schema-known exact associations and deterministic arithmetic/logic to **verified symbolic
  engines or compiled exact micro-circuits** behind BCIR's `verify` callback boundary, rather than
  burning neural capacity on tasks where SGD exhibits dead-neuron variance.
- Reserve learned neural weights for ambiguous, unstructured, and compositional generalization, and
  benchmark compiled sub-circuits honestly against plain C/compiler controls (as Exp A did).

---

## Part D. Post-Training Sub-1-Bit Compression & Deployment Guidance (`COMP-1`)

Controlled bare-metal C evaluation of LittleBit (`arXiv:2506.13771v5`) and LittleBit-2
(`arXiv:2603.00042v2`) on BCIR models
([BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md](BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md))
establishes four concrete training and inference engineering rules:

1. **Keep pretraining dense FP32/BF16 — never use sub-1-bit QAT as a training accelerator.**
   From-scratch sub-1-bit CE training on `wide512 @ 0.30 BPW` collapses (`12.82` vs `7.09` FP32
   PPL), and KD QAT imposes a **`1.97–3.08×`** training-step slowdown (`228–357 ms` vs `115.9 ms`
   FP32 at `0.55–1.00 BPW`) plus **`1.63×`** RAM (`216.7` vs `133.1 MiB` with teacher).
   Pretraining acceleration remains the sole job of `TRAIN-OPT-1..7`.
2. **Use BCIR's verified `Joint-ITQ + Clipped-STE + Output-KL (λ = 0)` QAT recipe instead of the
   published `SmoothSign(k=100) + λ=10·InterMSE` default.**
   Bare-metal C gradient telemetry exposed two destructive interactions in the published recipe:
   - *Joint-ITQ × SmoothSign gradient freezing:* Joint-ITQ rotates latent weights toward `±1`
     corners, zeroing `51.9–81.5%` of `SmoothSign(k=100)` gradients. Replacing `SmoothSign(k=100)`
     with **`Clipped-STE`** restores `100%` active gradient flow, improves PPL (`8.41` vs `8.43`),
     and speeds up native-C QAT backward by `1.22×`.
   - *Intermediate-MSE sign thrashing:* LittleBit Eq. 11's `10·InterMSE` increases sign-flip rate
     by `+65%` (`0.00110 → 0.00182`) and worsens 120-step PPL by `+0.63` (`8.12 → 8.75`). Pure
     **`Output KL` (`λ = 0`)** beats `2.5×` longer Eq. 11 QAT (`8.12` in 120 steps vs `8.16` in 300
     steps); when teacher RAM is unavailable, teacher-free `Dual-SVID + CE` (`8.44`, `83.6 MiB`)
     still outperforms Eq. 11 (`8.75`, `216.7 MiB`).
   - *Stacked validation (`wide512` 120 steps):* Combining `Joint-ITQ + Clipped-STE + Output KL
     (λ = 0) + GQA kv_factor = 2.0` drops `0.311 BPW` PPL from **`8.75 → 7.33`** (`-1.42` PPL,
     `3.0×` less sign thrashing, `116.3 ms/step`), and `COMP-1` Hybrid (`BCIRQ8` Attention + `0.30b`
     MLP) reaches **`7.26` PPL** (`+0.024` nats over FP32) at `114.4 ms/step`.
3. **Protect Attention (`12.5×` higher per-parameter sensitivity on `wide512`) and enforce $d \ge 512$.**
   At `0.30 BPW` on `wide512` (`6.165M` total; `6.029M` body projections), compressing `21.74%`
   attention projection weights (`1,310,720`) causes `+0.1235` nats CE loss vs only `+0.0355` nats
   from compressing `78.26%` SwiGLU MLP projection weights (`4,718,592`) — a `12.5×` higher
   relative sensitivity per parameter for this checkpoint, method, and bitrate (zero-shot
   `kv_single` retention is `100%` for `MLP_only` vs `9.4%` for `Attn_only`). Keep narrow models
   ($d < 512$) and attention layers on `BCIRQ8` (`8.50 BPW`, deterministic lossy per-group
   quantization $\hat{w} = q \cdot 2^e$, $|w - \hat{w}| \le 2^{e-1}$ via
   `bcir/kbcir/quantize.py:quantize_per_group`, subject to per-checkpoint CE and exact-recall
   qualification), applying `COMP-1` strictly to wide ($d \ge 512$) MLPs and `BCIR-MoE` experts.
4. **Use packed 1.0-bit/weight `LUT4-LANES` (1-token decode + 4-token `mb4` prefill) with
   shape/backend-calibrated GEMM dispatch.**
   Naive bit-packing and AVX-512 Sign-XOR lose on CPU. Exact 1.0-bit/weight 2-nibbles-per-byte
   AVX-512 LUT4 (`_mm512_permutexvar_ps`) delivers **`18.1×`** (`wide50m 0.30b`, `5.8 us`),
   **`71.4×`** (`7B 0.30b`, `152.6 us`), and **`224.5×`** (`70B 0.10b`, `296.7 us`) over FP16
   (`14.9–130×` over Q8 g32) in **isolated linear-layer** `N = 1` decode microbenchmarks (whole-model
   end-to-end latency must be qualified separately including attention, norms, and KV cache). Across
   batched prefill (`N = 4..256`), 4-token weight-reusing `packed1b_LUT4_mb4` beats dense `BCIR FP32
   kblock` everywhere (`2.6–8.0×` at `N = 64–256`), while its crossover against unpacked
   `LowRank-FP32` varies strongly with shape and rank (`N ≈ 64–128` on `wide512`/`wide50m 0.30b` vs
   `N > 128–256` on `wide50m 0.55b` and `Llama2-7B`); any LUT4-vs-GEMM prefill threshold must
   therefore remain provisional and calibrated per `(d_in, d_out, r, backend, threads)`.

---

## Part E. BCIR Precision Policy v0.1 (`P1–P6`) & Controlled Precision Frontier

Synthesizing all six archived `Modular-AI` precision findings (`gp-global` FP64 geometric cancellation
guard `0.00317 → 6.94e-18` vs `0.0262` FP32 input floor; `wedge-next`/`wedge-query-qware`
conditional Gram-determinant FP64 guard rescuing gradient norm `344,205 → 2.81`; `wedge-integrated`
microbatch trajectory divergence `1.82e-7 → 0.11–0.13` rel-L2; `wedge-pr818` BF16 `T=2048` recall
`95.31%` vs `89.06%` alongside `0.877×` AMD emulation slowdown; `BCIR-50M-Study` `771.25 MiB`
persistent FP32 training state at `50.544M` params) together with the LittleBit sub-1-bit study
establishes **precision per computational role** rather than uniform bit width:

| Numerical Component / Role | Validated Baseline Policy | Experimental Alternatives (Unqualified Until Gated) | Verification Priority |
|---|---|---|---|
| Master training weights | FP32 | FP32 masters + low-precision compute copies | Critical |
| Forward / backward GEMM operands | FP32 | Native BF16 (per-host qualified), scaled FP8, block-scaled FP4 | High / Critical |
| GEMM & gradient accumulators | FP32 | Conditional FP64 for diagnosed ill-conditioned ops | Critical |
| AdamW 1st / 2nd moments (`771 MiB` @ 50M) | FP32 | Block Q8 (1st moment); log/positive-scaled Q8 (2nd moment) | High / Critical |
| RMSNorm, attention logits, softmax, RoPE | FP32 | FP64 reference / selective rescue (long context) | Critical / High |
| Geometric wedge & Gram operations | FP32 + conditional FP64 guard | Conditioning-driven adaptive promotion | Critical |
| Deployment attention & narrow MLP ($d < 512$) | `BCIRQ8` (`8.50 BPW`, deterministic lossy, qualified per ckpt) | Group-scaled alternatives after qualification | Critical / High |
| Deployment wide MLP ($d \ge 512$) | `BCIRQ8` baseline | `COMP-1` LittleBit-2 (`0.30–0.55 BPW`, Packed-1b LUT4) | High |
| KV cache | Validated native FP32/FP16 | BF16 / Q8 / `Arch-4` MLA decoupled-RoPE latent cache | Critical |

### Numerical Verifier Contract (`P1–P6`) & Constrained Precision Objective

BCIR treats precision and execution policy $\Pi$ as a constrained optimization over compute, memory,
and transfer cost:

$$\Pi^* = \arg\min_{\Pi}\;\big[C_{\text{compute}} + C_{\text{memory}} + C_{\text{transfer}}\big]
\quad\text{s.t.}\quad
E_{\text{numerical}}(\Pi) \le \tau_n,\;\;
\Delta\text{CE}(\Pi) \le \tau_q,\;\;
R_{\text{correctness}}(\Pi) \ge R_{\min},\;\;
S_{\text{training}}(\Pi) = \text{stable}$$

where $\Delta\text{CE} = \text{CE}_{\text{candidate}} - \text{CE}_{\text{FP32}}$ maps directly to
the perplexity multiplier $\text{PPL}_{\text{candidate}} / \text{PPL}_{\text{FP32}} = e^{\Delta\text{CE}}$
(e.g., $\tau_q = 0.040\text{ nats} \iff +4.08\%$ PPL). Six verifier rules govern every precision
change:

- **`P1` (Explicit numerical semantics):** Record format, exponent policy, rounding mode,
  accumulator type, reduction order, subnormal/overflow behavior, and error bound; never silently
  swap arithmetic contracts (e.g., never select BF16 solely from a CPU feature bit).
- **`P2` (Separate storage, compute, and accumulation precision):** FP32 training masters, BF16/FP8
  compute operands, FP32/FP64 accumulators, and sub-1-bit deployment encodings are distinct stages.
- **`P3` (Risk-triggered precision promotion):** Escalate to FP64/FP32 selectively from measured
  conditioning indicators, cancellation residuals, gradient-norm anomalies, or nonfinite telemetry.
- **`P4` (Model quality governs lossy acceptance):** Weight Frobenius error alone is insufficient;
  verify held-out CE/PPL, per-seed limits, exact associative/ordered/counterfactual circuits, length
  extrapolation, and zero unexplained nonfinite values against a frozen FP32 reference.
- **`P5` (Full-trajectory training qualification):** Because `1.82e-7` step-1 gradient differences
  diverge to `0.11–0.13` weight rel-L2 (`wedge-integrated`), single-step parity is necessary but
  insufficient; qualify low-precision training (`FP32` vs `BF16` vs `FP8`/`FP4` and Q8 optimizer
  states at `10M`/`50M`) across multi-seed learning curves under equal-token and equal-time budgets.
- **`P6` (Mandatory provenance):** Record source checkpoint SHA-256, tensor role, calibration data,
  numerical contract, kernel/compiler version, hardware backend, error metrics, and pass/fail logs.

---

## Priority Execution Matrix

| Priority | Slice | Primary Metric Targeted | Dependencies |
|---:|---|---|---|
| **1** | `TRAIN-OPT-1` ($\mu$P + residual init) & `TRAIN-OPT-4` (fast C init / `init="skip"`) | Fix 99.8% clip saturation; cut 50M init `15.6s → <0.05s` | None (immediate on `main`) |
| **2** | `TRAIN-OPT-5` (`BCIR-FlashAttn-CPU` tiled training attention) | Cut attention B4/T2048 prob storage `2,000×`; remove `attention32` confound | `bcir_tensor.c` `INFER-ATTN` |
| **3** | `TRAIN-OPT-2` (causal suffix trimming + masked-target loss) | `~1.6×` speedup on variable-length training; clean multi-length batches | `bcir_decoder_train.c` ABI 6 |
| **4** | `MIXER-EXT` + `Arch-1` (`BCIR-DeltaNet`) & `Arch-2` (`BCIR-Hybrid-SWA`) | Solve 4-pair KV binding (`>80%`) + `T2048` recall + byte LM simultaneously | ABI 6 + `TRAIN-OPT-1..2` |
| **5** | `TRAIN-OPT-6` (`AVX512_BF16` `VDPBF16PS` contract) & `TRAIN-OPT-7` (Q8/Adafactor state) + Precision Frontier (`P1–P6`) | Qualify native BF16/FP8/Q8-state frontier at `10M`/`50M`; halve persistent state (`16 → 8 B/p`) | `bcir_tensor.c` / `bcir_decoder_train.c` |
| **6** | `TRAIN-OPT-3` (Tier M/L 10M–50M token scaling) + `Arch-4/5/6` + `WSP-1..4` | True scaling laws (`>= 1` tok/param), `4×` byte-patch throughput, auditable patches | Priorities 1–5 + `Modular-AI` archive contract |
| **7** | `COMP-1` (`BCIRQ8 v2` Q8-Attn + Sub-1-Bit Packed-LUT4 MLP & `LUT4-LANES`) | Whole-model & MLP decode speedup + `>= 3×` smaller edge artifacts ($d \ge 512$), gated by `P1–P6` | `bcir_q8_model.h`, `bcir_ai_kernels.h`, `wide10m/50m` |

---

## 2026-12-01 Empirical Precision Calibration (`BCIR-FP` 400M, `MPAT` & `AEDACI`)

Bare-metal ISO C11 evaluation at `405.055M` (`BCIR-Arch7d-400M`) and multi-seed `10M`
([BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md](BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md),
`Mecca-Research/Modular-AI` [PR #234](https://github.com/Mecca-Research/Modular-AI/pull/234),
commit `c6a9058887868143c865d877913d9f02404c16a9`) pins five operational training/precision rules
under `P1–P6`:

1. **`MPAT CGD` Kahan Master Updates Dominate `Philox-SR` on CPU:** Across 2-seed cosine-scheduled
   `10M` runs (`lr = 4e-4 → 4e-5`, strictly-within-budget `<=` equal-wall-time checkpoints),
   **`BF16_Master_Kahan_CGD`** achieves `3.1598` equal-wall-time CE (`15.5 st`, `941 ms/st`),
   beating `BF16_Master_RNE_Swamp` (`3.4844` @ `12.0 st`) and running **`2.00×` faster** than
   `BF16_Master_PhiloxSR` (`4.2855` @ `7.5 st`, `1,886 ms/st`). In 10K-step swamping sweeps,
   `BF16+Kahan` eliminates `100%` BF16-RNE stalls and beats `BF16+SR` by `10×–10^6×`. Conversely,
   even with exact forward/backward counter replay, `MXFP4_E2M1_PhiloxSR` degrades equal-token CE
   by `+0.0333` nats vs `MXFP4_E2M1_RNE` (`3.1269` vs `3.0937`). On live 400M training with exact
   mixer AD, **`RoleHetero_BCIR_FP` achieves the #1 best test CE (`4.8530`, `-0.0737` vs FP32)**.
2. **Co-Gate `KL_f64` & Top-1 Agreement Alongside `|ΔCE|` (`P4`):** On lightly trained `405.055M`
   weights (100% of parameters quantized per role), norm-shrinking `MXFP4_E2M1` lowers raw `ΔCE`
   (`-0.3464`) while causing `KL_f64 = 0.234` and `22.9%` top-1 flips (`MXFP4_E2M1_SR`:
   `KL_f64 = 0.608`, `31.2%` top-1 flips); co-gated `P4` (`|ΔCE| ≤ 0.04`, `KL_f64 ≤ 0.01`,
   `top-1 ≥ 90%`, `0` nonfinites) passes exactly `8/22` faithful configs (`FP64`/`FP32`/`FP16*`/
   `BF16*`/`MXINT8`/`BCIRQ8_v1`) and blocks all logit-damped distortion. Likewise, blind data-free
   `IWI5` on uncalibrated 20L `COMP-1` worsens CE (`+0.1146` nats) and requires validation/QAT
   gating.
3. **OCP MX v1.0 & Hardware-Qualified Lowering (`P1`):** With 100% packed weights, hardware `F16C`
   `FP16_RNE` speeds up stateful latent-cache 400M decode `1.36×` (`Arch7d`) / `1.30×` (`GQA`,
   `KL = 3.51e-6`), and `BCIRQ8_v1` (`8.50 bpw`, `410.4 MiB`) runs at `0.80×–0.81×` FP32 speed,
   whereas software-emulated `FP8`/`MXFP8`/`MXFP4` run `2.4×–11.7×` slower without native silicon
   support. In 6-bit OCP MX, `MXFP6_E2M3` (`1.19e-2` `KL_f64`, `91.7%` top-1) beats `MXFP8_E4M3`
   (`1.48e-2`) at `24%` fewer bytes and beats `MXFP6_E3M2` (`5.90e-2`) by `5.0×`, proving mantissa
   beats exponent inside `E8M0` blocks.
4. **Reject Learned `NEC-Net` from the Proof Path; Gate Offline Selectors (`Exp A & D`):** Learned
   `NEC-Net` cuts in-dist `400M` `MXFP4`/`COMP1_DualSVID` error `2.30×–2.40×` (`0.1153 → 0.0500` /
   `0.3643 → 0.1520`) but degrades worse than raw quantization under Laplace heavy tails
   (`+42%–84%` MXFP4; `+28%–50%` `COMP1_DualSVID`) and `20×` outliers; `Det-SVD` and `IWI5` stay
   strictly improving and scale-equivariant. On 100 held-out full contiguous 400M matrices with
   intact MX32 blocks and live OOD feature re-extraction, unverified ML selection leaks `11/100`
   (`Tight_MX8`) / `7/100` (`Mid_MX6`) / `1/100` (`OOD_12x`) violations, while BCIR's deterministic
   full-matrix verifier gate enforces **`0/100` independent violations** while saving **`-22.5%`
   storage** at the MX6 boundary (`151.4` vs `195.3 MiB`).
5. **Hardware-Grounded `AEDACI` Escalation Boundary (`Exp C1/C2`):** Neumaier, Ozaki-2 EFT, and
   `AEDACI` guards eliminate `4,640%` naive FP32 dot error at `κ = 10^8` (`0.00` error), and
   `AEDACI` cuts 2D wedge residuals `8,500×–470,000×`. Because scalar x86-64 `Always-FP64`
   (`3.4–4.1 ns/op`) is faster than per-op conditional branching (`6.2–17.4 ns/op`), scalar wedge
   and Gram reductions should execute directly in `FP64`, reserving [`FallbackGuardContract`](../../bcir/kbcir/precision_contracts.py)
   for tile-amortized SIMD/GPU/NPU kernels where `FP64` carries a `2×–64×` cost penalty.

---

## 2026-12-02 600M Tokens/Second Optimization Ladder (`BCIR-Opt` vs `BCIR-ASN1` vs `PyTorch` + Targets 1–3)

Scaling live training and inference to **`604.9M` / `608.4M` parameters** on a `10.51M`-token
native `bcir_bpe.c` corpus (`V = 4,096`, `2.554` UTF-8 B/tok,
[BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md](BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md),
`Mecca-Research/Modular-AI` [PR #235](https://github.com/Mecca-Research/Modular-AI/pull/235),
commit `db1951452ca41800b62b3b5799852fb01db67cdf`) locks in seven operational `tokens/second` rules:

1. **Optimal Training Context Window & `AdaBF16` RAM Advantage (`T = 512` Peak Post-WY):** Across
   `T ∈ {128, 256, 512, 1024}`, Chunkwise WY + 2T AVX2 `AdaBF16` lifts optimal training context to
   **`T = 512`** (**`36.6 tok/s`** `BCIR-ASN1`, `35.9 tok/s` `BCIR-Opt` vs `17.3 tok/s`
   `PyTorch-600M`, **`2.12×`**) while sustaining **`35.0 tok/s` @ `T = 1024`**. Because PyTorch
   `AdamW` requires `9,283 MiB` persistent state (`> 7.8 GiB` host RAM), `PyTorch-600M` must drop
   to `Adafactor` (relative RMS scaling `~0.025 × lr`, `-0.0122` nats in 180s), whereas BCIR's
   `AdaBF16 + Kahan-CGD` (`3,473 MiB` persistent, `4,422 MiB` peak RSS on `ASN1` vs `6,773 MiB` on
   the PyTorch runner) executes **`24` steps / `6,144` tokens (`35.6 tok/s`, `BCIR-ASN1`)** and
   **`23` steps / `5,888` tokens (`33.9 tok/s`, `BCIR-Opt`)** in `180 s` (`3.0×` more steps than
   `PyTorch-600M`'s `8` steps / `12.8 tok/s`), dropping held-out Val CE `-1.360` / `-1.370` nats.
2. **Training Kernel Target (2) LANDED — `P5`-Witnessed Sparse Active-Expert `AdaBF16` & Closed-Form
   Lazy-AdamW Momentum Catch-Up:** Fixing legacy column-major cache thrashing + 605M scalar `sqrt()`
   calls via fused 2-thread row-major AVX2+FMA `AdaBF16` with precomputed `inv_sqrt_vc` and exact
   on-demand waking-expert lazy catch-up cut optimizer wall time **`11.8×–12.7×` (`6,660–6,759 ms →
   527–570 ms`)**, lifting live 600M `T = 256` training **`+93.3%` (`17.29 → 33.43 tok/s`,
   `BCIR-Opt`)** and **`+105.8%` (`17.34 → 35.68 tok/s`, `BCIR-ASN1`)** (`+196.5%` / `+204.5%` at
   `T = 64`), exceeding `PyTorch-600M` (`12.8 tok/s`) by **`2.79×`** and `PyTorch-MoE-600M`
   (`22.3 tok/s`) by **`1.60×`**. Formally witnessed by **`P5-A`** (12-step 16-expert Sparse vs
   Dense `AdaBF16`, `45.8%` skipped: `max_weight_diff = 5.96e-8` [1 FP32 ULP], **`max_loss_diff =
   0.00e+00`**, `1T == 2T = 0` bit diffs) and **`P5-B`** (20-step full `AdamW` `(m_t, v_t)` closed-
   form geometric-series momentum catch-up: **`1.19e-7`** vs naive skip **`3.55e-3`**, `30,000×`
   tighter).
3. **Prefill Kernel Target (1) LANDED — Chunkwise WY Blocked `GDN-2` (`C = 32`) + Tiled GEMM
   Attention + 1-Barrier Parallel MoE:** Casting `GDN-2` into 7 `bcir_tensor_mm_kblock` GEMMs per
   chunk across 16 head tasks (`wy_max = 2.68e-7`, `1T == 2T = 0` bit diffs; real 600M `T = 128`
   logit parity `6.42e-6`) plus tiled causal attention and 1-barrier parallel MoE (`48 → 1`
   barriers/layer) lifted `BCIR-ASN1-600M` prefill **`1.61×–1.94×` to `187.1–196.4 tok/s` (`80.3
   GF/s`) @ `T = 512`** and **`195.0 tok/s` @ `T = 1024`** (**exceeding `PyTorch-MoE-600M` MKL's
   `77.3 GF/s` with zero BLAS**), `BCIR-Opt-600M` to `183.7 tok/s` (`75.1 GF/s`), and
   `BCIR-Dense-600M` `1.47×` to `75.5 tok/s` (`95%` of `PyTorch-600M` MKL `79.3 tok/s`).
4. **Bit-Plane SIMD `MXFP6_E2M3` + Tiered Flash-MLA + Multi-Token Batch Decode & Haswell Format
   Discipline:** 4-row branchless AVX2 X.692 ECN bit-plane `MXFP6_E2M3` (`64/64` codepoints &
   `67 × 128` matvec `0` bit diffs vs scalar) + COER `OPTIONAL` dynamic-K lifts `B = 1` decode to
   **`41.46 tok/s` init / `40.81 tok/s` trained `P4`-passing** (`5.71×` vs `PyTorch-600M` `7.26
   tok/s`, `3.09×` vs `PyTorch Dyn QINT8` `13.42 tok/s`), with 2-thread Flash-MLA sustaining `21.08
   tok/s` @ `4K` (`16.34×`), `8.53 tok/s` @ `16K` (`26.66×`), and tiered L3 Sink+Window (`S = 4`,
   `W = 512 = 3.4 MiB`) + Cold `Q4` KV fitting `128K` in **`489.1 MiB`** (`124.4 MiB` KV, `1.19
   tok/s`, `1T == 2T = 0` bit diffs, `top1 = 1` where uniform `FP16` drops `top1 = 0`; `ColdQ8`
   `232.0 MiB`, `1.21 tok/s`, `KL = 1.12e-3`, `top1 = 1`).
   Register-reused batch decode (`B = 4..8`, raw `0` bit diffs vs `B = 1`) reaches **`55.46–60.60
   tok/s` (`BCIR-ASN1`, `7.64×–8.35×` `PyTorch-600M`)** / **`55.71 tok/s` (`BCIR-Opt`, `B = 8`,
   `7.67×` `PyTorch-600M`)** by amortizing DRAM traffic from `136.9 → 33.4 MiB/tok` (`BCIR-ASN1`,
   distinct batch working set `267.5 MiB > 45 MiB` L3, `dram = 7.32 → 1.87 ms/tok`) and `164.3 →
   39.5 MiB/tok` (`BCIR-Opt`, distinct WS `316.3 MiB`); on Haswell AVX2, keep cold/streaming weights
   quantized and pre-unpack only the `<= 24–32 MiB` L3-hot slice into `FP16` (`F16C`, `+21%–+87%`
   faster when L3-resident at `B = 1`).
5. **Hardware `PCLMULQDQ` CRC-32 (`bcir_digest_hw.c`) & §4.3 Discipline on Codec Claims:**
   Directly closing PR #814 §1's open hardware-CRC recommendation, `bcir_digest_hw.c` (`PCLMULQDQ`)
   checksums StreamPack and HAM Tier 3 shard payloads at **`15,999 MB/s`** (`9.96×` faster than
   portable slicing-by-8 at `1,606 MB/s`, bit-exact parity). Single-host x86-64 codec-call
   observations for grouped `UPER-12` vs `BTKS raw16` remain strictly inside the dated measurement
   report ([BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md](BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md) §2)
   and are **not** promoted into a cross-architecture roadmap rule until paired `x86-64` +
   `aarch64` whole-process comparisons satisfy
   [`BCIR_INTERFACE_PHASE_ROADMAP.md §4.3`](../BCIR_INTERFACE_PHASE_ROADMAP.md).
6. **Target (3) — 3-Tier `BCIR-HAM` Sharding/Caching, Out-of-Core `1.67B`/`3.18B` MoE & Small-Host `TMSAO` Rules (`HAM-UPG-1..8`):**
   On the confirmed 2-vCPU Haswell-EP host (`AVX2/FMA/F16C/PCLMULQDQ`, NO AVX-512/AMX, `45 MiB` L3,
   `7.77 GiB` RAM, `661.2 MB/s` cold disk), serving `BCIR-ASN1-600M`'s `384` `UPER-Q4` experts
   (`243.0 MiB` physically freed from heap before bounded/disk timing) from Tier 3 disk proved:
   (a) below the active working set (`32` slots = `20.25 MiB`), `HAM_LFU_HotPin` (`71.6%` hit,
   `20.43 tok/s`) beats scan-thrashing `HAM_LRU` (`0.0%` hit, `10.32 tok/s`) by **`1.98×`**;
   (b) at `64` slots (`40.5 MiB < 45 MiB L3`), `HAM_LRU` hits `99.5%` and reaches **`97.9%` of
   `All_In_RAM` (`40.40` vs `41.26 tok/s`, `6.0×` less expert RAM, projected standalone packed
   serving `162.2` vs `364.7 MiB`, `0` bit diffs & `R11 data_gen` invalidation verified)**;
   (c) multi-stream cold-disk batching (`NoCache_ColdDisk`, `0` RAM slots) shrinks disk reads
   `6.04×` (`22.94 → 3.80 MiB/tok`) and jumps `3.11×` (`6.09 → 18.93 tok/s` at `B = 8`;
   `32`-slot `HAM_LFU_HotPin` reaches `20.89 tok/s` @ `B = 1` [`77.2%` hit] and `23.85 tok/s` @
   `B = 8`), while live out-of-core **`1.67B` (`810 MiB` disk)** and **`3.18B` (`1,620 MiB` disk)**
   MoE pools streamed through `64`-slot `HAM_LFU_HotPin` (`189.2 MiB` projected RAM, `95.8%` hit,
   `0` bit diffs, fail-closed on shard errors) reach **`62.0` / `71.7 tok/s` MoE stage (`35.6` /
   `38.5 tok/s` est. full model — `4.38×–4.88×` faster than `NoCache`)**;
   (d) on 2-vCPU hosts, a 3rd userspace prefetcher thread contends with the 2 AVX2 workers (`comp`
   `24.2 → 33.7–35.8 ms`, `28.28 tok/s` at `64` slots), motivating zero-thread `io_uring`/DMA
   completion rings (`HAM-UPG-3`) alongside `HAM-UPG-1..8`. `TMSAO-1/2/4` are verified; `TMSAO-3`
   is explicitly refused under BCIR `G7` / Stage 6.
7. **Small-Batch Training Amortization (`GA >= 4`) & Out-of-Core `AdaBF16` Optimizer Offloading
   (`Stage 4`, verified Stage 0 BPE corpus):** Running unaccumulated short sequences (`T = 32, GA =
   1`) collapses arithmetic intensity to `5.6 FLOPs/Byte` (`opt = 16.3%`, `11.61 tok/s`, `3.24×`
   below peak) and inflates gradient-norm `CV` (`33.79%` at `T = 64, GA = 1`, `11.21 ± 3.79`).
   Gradient accumulation (`GA = 4`, verified by a `GA = 2` vs `GA = 1` identical-microbatch
   gradient-norm equality check in Stage 0) cuts optimizer share `3.1×–3.4×` at constant activation
   memory — lifting `T = 256, GA = 4` (`eff = 1,024`) to **`37.66 tok/s` (`AI = 87.5 F/B`, `opt =
   2.2%`, outrunning `T = 512, GA = 1` `35.74 tok/s` at half the activation RAM)** and reducing
   `T = 64` gradient-norm `CV` to `28.79%` (`-35%` std at identical RAM), while native longer
   context `T = 256, GA = 1` drops `CV` further to **`18.49%` (`1.83×` lower than `T64·GA1`)**.
   Pairing `eff_tokens >= 2,048–4,096` with layer-streamed out-of-core `AdaBF16` (`32.1 MiB` staging
   buffers vs `2,347.5 MiB` in-RAM state = **`2,315.5 MiB` [`98.6%`] projected standalone persistent
   optimizer-RAM reduction**, certified at **`0` bit diffs** against retained in-RAM reference
   weights across all `604.9M` parameters) amortizes host disk I/O (`4,210 ms/step`) down to
   **`2.06 ms/tok` (`eff = 2,048`) / `1.03 ms/tok` (`eff = 4,096`)** (`~0.68 ms/tok` projected on
   `7 GB/s` Gen4 NVMe) — unlocking `1.5B–3.0B` training inside `7.8 GiB` RAM.
