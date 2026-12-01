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
> - `BCIR-Arch7d-10M` reference configuration, curriculum & `4×` extrapolation report:
>   [BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md](BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md)
> - Weight-Space Programming (`WSP`), Live State-Space Programming (`SSP-Live`), and Self-Improvement
>   Memory (`SIM`, `arXiv:2611.18856`) hybrid control report:
>   [BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md](BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md)
> - Literature-grounded 7-upgrade `Arch-7d` performance report (`AdaGC`/Kahan, `FWP-Snapshot`, `COEV-1`, `CIG`+Turbo, `IWI5`):
>   [BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md)
> - `100M` & `200M` `BCIR-Arch7d` scaling, cubic Muon amortization, `TRAIN-OPT-11`, `128K` decode & `64K` recall-horizon report:
>   [BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md](BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md)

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

### `TRAIN-OPT-11`: Layer-Boundary Activation & `GDN-2` WY Chunk Rematerialization (`T >= 4K` on `8 GiB` Hosts)

**Observed bottleneck (`arch7d-100m-200m-longctx-study/results/stage1_arena_context_scaling.csv`, `Modular-AI` PR #233 `02a5f2e`):**
Once `TRAIN-OPT-5` (`online_softmax=1`) eliminates quadratic attention probability buffers (`2,048×` cut at `T=4,096`), `BCIR-Arch7d`'s remaining training arena at `100M` (`8.52 GiB` at `T=4K`) and `200M` (`7.72 GiB` at `T=2K`, `14.08 GiB` at `T=4K`) is dominated by **stored `GDN-2` WY linear chunk caches (`720/1,440 MiB` at `100M T=2K/4K`; `1,200/2,400 MiB` at `200M`) plus `mHC C=2` dual-stream layer activations**, capping un-rematerialized `8 GiB` training to `T=1K–2K`.

**Proposed engineering change:**
- Add opt-in `layer_remat = 1` inside `runtime/c/bcir_mixer_ext.c`: store only per-layer input residual states (`2 × B × T × d` for `mHC C=2`) and `GDN-2` chunk-boundary states $S_{[c]}$ during forward, recomputing per-layer `Canon-AC`, `GDN-2` WY solves, and `SwiGLU` activations on the fly in backward using a single shared layer scratch arena (`~6–8×` activation RAM reduction).
- **Acceptance gate:** `0` bit drift vs un-rematerialized gradients (`1T == 2T`), `< 1.35×` step wall overhead, and `BCIR-Arch7d-100M` / `200M` training cleanly at `T = 4,096–8,192` inside an `8 GiB` host RAM envelope.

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
[`training/SLM_ROADMAP.md`](../../training/SLM_ROADMAP.md) §2.6 (`SLM-6`):
- Route schema-known exact associations and deterministic arithmetic/logic to **verified symbolic
  engines or compiled exact micro-circuits** behind BCIR's `verify` callback boundary, rather than
  burning neural capacity on tasks where SGD exhibits dead-neuron variance.
- Reserve learned neural weights for ambiguous, unstructured, and compositional generalization, and
  benchmark compiled sub-circuits honestly against plain C/compiler controls (as Exp A did).

### Verified `WSP-1..3` & Tier 1 `SSP-Live` Empirical Evidence ([BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md](BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md), `Modular-AI` PR #231 `d823c20`)
Re-auditing Takehi et al. (*Sparks of Weight-Space Programming*, Nov 2026) revealed that `Qwen3.5-0.8B`
is a **`3:1` hybrid (`18× Gated DeltaNet + 6× full_attention`, `attn_output_gate=true`, `conv k=4`)**
whose winning Exp 8 edits landed exclusively on deep `full_attention` layers (`L15, L19 ≡ 3 mod 4`) —
structurally isomorphic to `BCIR-Arch7d-10M`'s `L3 NoPE-MLA + G1`. An `18`-arm bare-metal C11 audit on
trained `BCIR-Arch7d-10M` (`BCIRQ8 v1`) plus matched `2.6M` 3-architecture training (`163,840` tokens)
establishes four rules:
1. **`WSP-1` & `WSP-2` operationalized:** Zero-pickle `bcir.wsp1.weight_patch.v1` manifests emitted for
   `L3.wdown` (`k=64`, `0.326%` coords) and `L3.bg` (`3` scalars = `0.00003%`); `WSP-2` sentinel passes
   on `BCIR-Arch7d-10M` in `3.7 ms` (`0` outliers `> 8× median`, `wdown` max/median `1.14–1.43`).
2. **Global-anchor localization vs uniform-GQA failure:** On `BCIR-Arch7d-10M`, gradient-free activation
   contrast peaks at `L3 NoPE-MLA` (`6.121` vs `1.867` at `L0`), where sparse `L3.wdown` (`k=64`) gains
   **`+7.45`** (`20.18 → 27.63`), beating `L0/L1/L2`, dense `L3` (`24.45`, `14.5×` denser), and
   matched-norm random control (`20.17`, `-0.01`). Modifying **`3` `L3.bg` `G1` biases** beats zeroing
   `32,430` `L3.wo` coords (`21.15` vs `20.66`, `KL=0.00031`). Conversely, parameter-matched uniform
   `GQA_Full_2M` fails WSP on **`0/4` layers (`-7.77` to `-0.55`)**, while `Canon-AC` (`19.25`), static
   `GDN-2` gate shifts (`19.12`), and `mHC` streams (`20.18`, `0.0` KL) are structural traps/invariants.
3. **Tier 1 `SSP-Live` beats single-layer static `WSP` at zero KL:** Adaptive online `GDN-2` state-echo
   damping (`S_t` damp + erase boost on 4-gram echo) jumps to **`30.48` (`+10.30`, `0` weight mutations,
   `0.0000` KL)**, and adaptive `NgramGuard` reaches **`78.93` (`loop 100% → 40.6%`, `dist4 93.3%`,
   `0` KL)** — establishing strict Tier 1 (`SSP-Live` / harness) precedence over persistent weight edits
   for ephemeral decoding attractors.
4. **`WSP` never replaces training (`WSP-3` SGD control):** Eight native C11 `Opt_Q8_Muon` steps
   (`26.2 s`) simultaneously lower held-out CE (`-0.0067` nats) and lift score to `34.51`, beating every
   static single-layer `WSP` edit.
5. **Follow-on 7-Upgrade Control, Co-Evolution & Verification Laws ([BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md), `Modular-AI` PR #232 `616caec`):**
   - **Echo-gated Output-Boundary Control (`arXiv:2611.20953`):** Confirms `final_norm_gain` alone is argmax-invariant (`27.43 → 27.43`, `+0.092` dCE), while `13` boundary scalars (`gain=0.75` + `12` loop-token biases) jump `27.43 → 89.55` (`loop 90.6% → 9.4%`, `0` latency tax); deploy strictly echo-gated (`ctrl_apply_always=0`) to avoid `0.134` static KL.
   - **`BCIR-FWP-Snapshot` Revisable Fast Weights (`arXiv:2102.11174`, `arXiv:2610.12668`):** `0.750 MiB` FP64 (`134 us` save / `131 us` restore) / `0.375 MiB` FP32 `GDN-2` snapshot + rank-1 backward delta-rule erasure jumps stall recovery `27.43 → 76.56` (`loop 28.1%`, beating Blind Reset `30.66` and pure Rollback `72.80`) while retaining `96.97%` of $S_t$ and recovering `96.8%` of mid-episode stall prefix loss (`+0.00222` vs `+0.13692` Blind Reset).
   - **Anchored On-Policy Localized Co-Evolution (`COEV-1`, `arXiv:2605.27276`, `arXiv:2609.09134`):** Unanchored on-policy SFT collapses (`+0.125–0.223` dCE). Masking `68.75%` of non-failing tokens via `BCIR_EXT_IGNORE` + `50%` pretraining-corpus anchoring is the **only** law clearing `P4` (`+0.0213 <= +0.04`) while maximizing active-harness score (`71.54`, `+15.75` = `1.77×` OffPolicy's `+8.91`).
   - **Forward-Only `ES`/`MeZO` vs Matched-Budget `Best-of-K` (`arXiv:2509.24372`, `arXiv:2607.12227`):** In inference-only RAM (`0` backward passes), `ES` beats `MeZO`/`Random` on the `520`-param Tier-2 surface (`36.71` vs `34.63`/`31.05`, `dCE=-0.00019`) and recovers `-0.01608` nats + `+3.72` pts on `COMP-1` `12` MLP scales; zero-edit `Best-of-4` hits `98.98` (`0.0%` loops, `0.0` KL) whenever `4.37×` per-query latency (`1356` vs `310 ms/p`) is affordable (`Best-of-8 = 99.52` at `7.91×`).
   - **Muon `WeightWatcher` ESD, `Tracr` Circuits & `IWI5` Data-Free `COMP-1` RMS Restoration:** Muon orthogonalization preserves full spectral rank (`48.2` @ 2M, `92.7` @ 10M vs AdamW `-18.5%` contraction) and raises ESD $\alpha$ to `5.7–7.4` (disproving SGD `[2,4]` HT-SR thresholds for Muon and confirming `P4` remains mandatory). Compiled `Tracr` parity/Dyck-1 hit `100.0%` exact vs `51.2%`/`98.1%` 3-seed Adam. On `IWIBench`, **`IWI5` (analytical data-free Frobenius RMS restoration across `12` wide `COMP-1` MLPs, `0` forward passes, `0` data) recovers `-0.11107` nats (`PPL 8.19 → 7.33`)**, while `IWI2`/`IWI3` document null/reversal bounds of naive mid-MLP/norm projection steering.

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

### Completed `50.54M` Precision Frontier & Operational Gate Findings ([BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md))

Executed bare-metal C11 benchmarks on `Intel(R) Xeon(R) 6985P-C` and `Intel(R) Xeon(R) CPU @ 2.30GHz`
(2T, `clang 23.1.6`, `-ffp-contract=off`, archived in merged `Modular-AI` PR #228 at
`8cc3f234be0bc84009b79f152ab55995ada9a499` and PR #229 at `529f3f2eae601c5a39d2ffa5543e0f57795f044d`)
establish eight operational rules for BCIR training and deployment:

1. **Optimizer-state compression outweighs inference weight precision for training RAM — and `Opt_Q8_Muon_BF16Grad` (`7.07 B/p`) sets a new frontier:** At `50.54M–50.74M` (`wide50m`), `Opt_Q8_BF16Grad` (`8.05 B/param`, `387.86–389.37 MiB`) saves **`383.3–384.8 MiB` (`-49.7%`)** while matching FP32 test CE within `-0.0009` nats; `Opt_Adafactor` (`12.01 B/param`, saves `192.3–193.1 MiB`) remains the wall-clock Pareto winner at tiny update batches (`N <= 512`). Extending beyond the initial list in ABI 6 (`runtime/c/bcir_precision.{h,c}`), **`Opt_Q8_Muon_BF16Grad`** (`Muon-8L/AdamW-32 + BF16Grad`, `arXiv:2509.23106v3`) pushes `wide50m` persistent state down to **`342.17 MiB` (`7.07 B/param`, saving `432.03 MiB` / `-55.8%`)**, matches FP32 Muon within `+0.0004` nats on `wide512`, and beats FP32 AdamW on `wide10m 3:1 Hybrid-DN+GQA` by **`-0.0920` nats (`PPL 9.12` vs `10.00`, 2 seeds) at `2.24×` less RAM**. Because Newton-Schulz carries a fixed per-update cost (`5.92×` at `N=256`, amortizing to `1.62×` at `N=2048` and `~1.15×` at `N=8192`), adopt `Opt_Adafactor`/`Opt_Q8_BF16Grad` for tiny batches (`N <= 512`) and **`Opt_Q8_Muon_BF16Grad`** once `N >= 2048` (via batch size or gradient accumulation).
2. **Equal-token vs equal-time separation on non-AMX CPUs (`P1` / `P5`):** At `50.54M` equal tokens
   (`120` steps, `30.7k` tokens), all 10 policies (`FP32`, `Q8+BF16Grad`, `Adafactor`, `BF16_NDT`,
   `BF16_VDP`, `FP8 E4M3/E5M2`, `MXFP4`, `Asym MXFP4/FP8`, and region-mixed policies) clear the `+0.04`
   nat gate with zero nonfinites. At **equal wall time (`94.8 s`)**, `FP32_Ref` (`2.4225` val CE) and
   `Opt_Adafactor` (`2.4400`) beat every emulated low-precision compute path (`2.4673–2.6524`) because
   `fp32_kblock` (`273.3 GF/s`) outpaces non-AMX `bf16_ndt` (`161.2 GF/s`) and `bf16_vdp_avx512`
   (`121.0 GF/s`). Hardware probing across Sapphire Rapids and Granite Rapids pins `VDPBF16PS` to
   `ftz(fmaf(a0, b0, ftz(fmaf(a1, b1, acc))))` (`0` bit mismatches).
3. **Separate Attention/MLP quantization-policy regions (`P2` / `P3`):** On `pilot1m` (`d=192`),
   uniform `MXFP4` fails (`+0.0481` nats), while `Region_FP32Attn_MXFP4MLP` (`+0.0141`) and
   `Region_FP8Attn_MXFP4MLP_Q8Opt` (`+0.0138` at `8.05 B/param`) rescue `>70%` of the error. At
   `50.54M`, keeping Attention in FP32 cuts `P3` conditional FP64 guard promotions `36.4×` (`364 → 10`).
4. **`TRAIN-OPT-1/2/4/5` verified across scales:** `mup_v1` lowers held-out test PPL across `0.86M`
   (`10.54 → 9.69`), `6.16M` (`11.31 → 10.60`), and `50.54M` (`15.71 → 14.31`, `-0.093` nats); raising
   `grad_clip` to `3.0` drops post-warmup clip saturation from `100.0%` to `0.0% / 2.6% / 42.6%`
   (tracking natural $\sqrt{L}$ grad-norm scaling). `TRAIN-OPT-2` delivers `2.54×` real speedup on
   padded KV batches (`max_loss_diff = 3.02e-7`); `TRAIN-OPT-4` cuts startup `5.4–20.8×` vs Python
   stdlib without `2×` peak-RSS doubling; **`TRAIN-OPT-5` (`online_softmax=1` in `bcir_mixer_ext.c`)**
   cuts `GQA` probability buffers **`512.0×`** at `T=1024` (`512.00 → 1.00 MiB`, `0` bit drift `1T == 2T`).
5. **Production `COMP-1` / `P1–P6` Deployment Policy implemented & baselined (`Exp 5`):** Native
   `LUT4-LANES` (`runtime/c/bcir_ai_kernels.{h,c}`), MLP-only `BCIRQ8 v2` (`runtime/c/bcir_q8_model.{h,c}`,
   `bcir_llama.c`, `bcir_decoder_gem.c`, `bcir/frontends/models/weights_io.py`), and the `P1–P6`
   qualification engine (`bcir/frontends/models/deploy_policy.py`) are implemented and anchored by the
   permanent `bcir.deploy_baseline.v1` checkpoint in merged `Modular-AI` PR #228 at commit
   `8cc3f234be0bc84009b79f152ab55995ada9a499` (`wide512` KD-QAT `ADMITTED_HYBRID_V2` at `2.05 MiB` /
   `3.05×` cut / `+0.0096` nats with frozen Q8 attention and `bcir-qualify` GEM parity; `wide50m`
   zero-QAT PTQ and narrow `wedge128` automatically promoted via `P3`/`P4` to `PROMOTED_Q8_V1`).
6. **Production ABI 6 `MIXER-EXT` + `Arch-7d` + `1.024M`-Token `T=256` Pilot (merged `PR #229`, `529f3f2`):**
   Landed in `runtime/c/bcir_mixer_ext.{h,c}`, `runtime/c/bcir_precision.{h,c}`, and
   `bcir/hosted/models/mixer_ext.py` (preserving ABI 5 untouched). Over `1,024,000` real tokens at
   `T=256, B=8` (`online_softmax=1`, `~0.85–1.0` tok/param), **`Arch-7d` (`GDN-2 + G1-NoPE-MLA +
   Canon-AC + mHC2`) + `Opt_Q8_Muon_BF16Grad`** achieves a triple Pareto win: untouched test PPL
   **`4.81`** vs `Arch-7d + Adafactor` (`5.23`), `Arch-2 Hybrid-DN+GQA` (`5.55`), and `GQA_Full`
   (`6.47`, `-0.2949` nats / `-25.5%` PPL), faster wall time than `GQA_Full` (`511.0 s` vs `526.5 s`),
   lowest persistent RAM (`8.76 MiB`), `4.84×` lower peak activation amplitude (`2.15` vs `10.42`),
   and verified crash-atomic 0-bit-drift mid-run checkpoint resume with full optimizer state restore across
   all 7 optimizers (`bcir_ext_{opt_state_bytes,save_opt_state,load_opt_state}`).
7. **Verified `10M` Progressive Curriculum, Equal-`LR(tokens)` Context Ablation & Scale-Factor `COMP-1` QAT ([BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md](BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md), merged `Modular-AI` PR #230 `8039838`):**
   - **Equal-`LR(tokens)` Short-Context & Progressive `T=128 → 256 → 512` Curriculum Law:** On `BCIR-Arch7d-10M` (`10.037M` params, `d=512, L=4, ff=928, mla_dc=128, gate_rank=32`), holding both token budget (`196,608` tok) and token-indexed `LR(tokens)` (`warmup = 32,768` tok, cosine `3.0e-3 → 3.0e-4`) strictly identical, `T=128` (`192 × 1,024` Muon steps) beats flat `T=256` (`96 × 2,048` steps) by **`-0.1788` nats (`PPL 6.56` vs `7.84`)** on untouched `T=256` test and **`-0.1829` nats (`PPL 6.53` vs `7.84`)** on zero-shot `T=512` test while beating `Flat T=256` at equal wall time and cutting warmup arena `43%` (`484.6` vs `850.7 MiB`). Extending across `1,114,112` real tokens with 0-bit-drift cross-stage `Opt_Q8_Muon_BF16Grad` (`68.2 MiB` pers., `-55.5%` vs FP32) handoff reaches **`val PPL 4.05` (`BPB 2.019`)**, untouched test **`PPL 4.30` (`T=512`)**, `0.0%` clip hits across Stages 2–3, and **`4×` zero-shot fixed-target extrapolation to `T=2048` (`PPL 4.21` with `-0.0004` nat drift on identical `2 kB` tail targets and strictly monotonic `4.43 → 4.21` PPL on identical `16 kB` spans, `1.75 MiB` state)**.
   - **Muon Spectral Preservation vs `COMP-1` Factor-QAT & Data-Free RMS Restoration (`IWI5`):** Because `Opt_Q8_Muon_BF16Grad` maintains high MLP spectral rank (`r90 = 64.50–69.7%`, `stable_rank = 92.7–167.6`), zero-QAT 1-bit `COMP-1` PTQ incurs `+0.6782` nats while `BCIRQ8 v1` (`9.87 MiB`, tracked artifact) stays within **`+0.0001` nats**. Always apply **analytical data-free Frobenius RMS restoration (`IWI5`, `12` scalars, `0` forward passes, recovers `-0.11107` nats immediately)** followed by **Exact Differentiable Scale-Factor `COMP-1` QAT** (which recovers `-0.2903` nats / `42.8%` of the PTQ gap in `32` steps without STE sign-flip shock) or inference-RAM `ES` (`-0.01608` nats in `24` rollouts).
8. **Production ABI 6 Upgrade 1 — Per-Tensor `AdaGC` + FP32 Kahan Rounding + Per-Group `cos(g_t, m_{t-1})` Telemetry ([BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md), `Modular-AI` PR #232 `616caec`):**
   Implemented natively in `runtime/c/bcir_precision.{h,c}`, `runtime/c/bcir_mixer_ext.{h,c}`, and `bcir/hosted/models/mixer_ext.py` with `0`-bit-drift `1T == 2T` and `BCIROPT1` v2 resume (preserving v1 byte-for-byte when off). Composing `AdaGC` *under* `grad_clip=3.0` beats global-only clipping on `2/2` `Arch7d_2M` seeds (`2.28800` vs `2.28916`, `895.8` vs `890.0 tok/s`) and `10M` continuation (`1.43840` vs `1.43851`, `+531.5 KiB` Kahan RAM on `embed`/`norm`). Negative rules: never drop `grad_clip=3.0` (OOD spike stress test regresses `+0.0241` nats without global ceiling), and keep raw `cos(g_t, m_{t-1})` diagnostic-only at small batches (`B=4` reactive OPAL throttling regresses `+0.0197` nats).
9. **Verified `100M`/`200M` Bare-Metal Scaling, Cubic-Width Muon Law, `TRAIN-OPT-11`, Depth-Scaled `IWI5` & Long-Context Continuation Rule ([BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md](BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md), `Modular-AI` PR #233 `02a5f2e`):**
   - **Cubic-Width Muon Amortization ($N_{\text{break}} \propto d$) & $\sqrt{d}$ LR Rule:** Because `NS5` scales as $O(L d^3)/\text{step}$ (`~0.99 s` @ `10M`, `~23.0 s` @ `100M`, `~62.5 s` @ `200M`), default to `Opt_Adafactor_BF16Grad` (`43.0 / 45.3 GF/s`) or `Opt_Q8_BF16Grad` (`37.4 / 37.0 GF/s`, `8.05 B/p`) for small interactive batches (`N < 4K` @ `100M`, `N < 8K` @ `200M`); enable `Opt_Q8_Muon_BF16Grad` (`7.04 B/p`, `688.3 / 1,400.5 MiB` — `2.27×` below FP32) once gradient accumulation reaches `N ≥ 4K–16K` paired with $\sqrt{d}$-scaled LR (`~0.015–0.02`) to prevent $1/\sqrt{d}$ step-RMS under-stepping.
   - **Live `100M`/`200M` Progressive Curriculum & Controls:** `BCIR-Arch7d-100M` (`102.455M`, `20.5K` tok, `test PPL 12.12`, `peak 3.77 GiB`) and `BCIR-Arch7d-200M` (`208.741M`, `11.3K` tok, `test PPL 14.48`, `peak 6.58 GiB`) ran progressive `T=256 → 512 → 1024` with `0` NaN and `BCIROPT1` v2 `0`-bit resumes, beating matched `GQA_Full` controls by **`-0.766` nats & `+17.5%` faster (`100M`)** and **`-3.697` nats & `+20.3%` faster (`200M`)**.
   - **Mandatory Zero-Cost `IWI5` Depth Scaling on `COMP-1`:** Data-free Frobenius RMS restoration scales superlinearly with depth (**`-0.17281` free nats / `38.5%` gap cut at `12L 100M`**; **`-0.32108` free nats / `51.4%` gap cut at `16L 200M`** with `0` forward passes) and must run automatically on every `COMP-1` export.
   - **Long-Context Continuation & Recall Rule:** While `BCIR-Arch7d` extrapolates LM PPL/accuracy cleanly to **`128×` (`64K`, `PPL 4.766 → 4.784`, exact `52.34%`)**, zero-shot exact needle recall extends `4×–8×` `T_train` (`2K–4K` from `T_train=512`), with Decoupled `RoPE-MLA` breaking hybrid recurrent laziness (`T_≥90% = 2K`, `T_≥50% = 4K`, #1 4-key MQAR). Guaranteeing `≥90%` needle recall at `64K–128K` requires `TRAIN-OPT-11` layer-boundary rematerialization + `T_train ≥ 8K–16K` long-context continuation with Decoupled `RoPE-MLA` (or retrieval-head forcing).

---

## Part F. Continual Recursive Self-Improvement Memory (`SIM-1` – `SIM-4` & `bcir.sim.cig.v2`, `arXiv:2611.18856`)

Following Yu et al. (*Self-Improvement Memory Enables Continual Recursive Self-Improvement*, Google,
Nov 13, 2026, `arXiv:2611.18856`) and BCIR's empirical evaluation across `5` real continual shifts plus
an `n = 10` paired-seed study ([BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md](BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md),
`Modular-AI` PR #231 `d823c20`) and the sequential 4-regime continual forgetting study ([BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md), `Modular-AI` PR #232 `616caec`), BCIR governs post-training harness adaptation, `SSP-Live` tuning, and `WSP` / `COMP-1` recovery under four outer-loop rules:

- **`SIM-1` (Outer-Loop Problem-Grouped Ledger `bcir.sim.v1`):** `SIM` lives strictly on the
  **outer-loop Proposer + Selector** — never injected into the policy model's inference context window.
  Entries are indexed by `problem_id` and preserve `{root_cause_hypothesis, action_family, locus,
  rationale, predicted_outcome [written pre-eval], observed_outcome [fixed/missed/regressed/KL],
  accepted, provenance}`, **never deleting failed or regressing attempts**.
- **`SIM-2` (Cross-Shift Continual Transfer Evidence, Strictly Isolated Cold Caches):** Across `5/5`
  real BCIR continual shifts, `Full_SIM (H_S, M_S)` finishes #1 (or ceiling-tied at `99+`, `mean 98.19`
  vs `86.57` Transfer, `+11.62` pts; mean loop `1.7%` vs `21.7%`; mean retention `94.07` vs `65.62`):
  `+4.20` over `Harness_Transfer` on Cross-Dataset (`10M Prose → Structured`), **`+6.24`** (`1.37×`
  faster cold wall `65.6s / 13 evals` vs `89.9s / 15 evals`, **`9.3×` stronger source retention `78.28`
  vs `8.41`**) on Cross-Family (`GQA-2M → Arch7d-10M`, where `Problem_Only` drops `-2.26` below
  `Harness_Transfer`), and **`+47.65`** (`1.28×` faster cold wall `82.7s / 16 evals` vs `106.1s / 18`,
  **`4.58×` stronger source retention `97.45` vs `21.26`**, rescuing negative transfer where both
  `Harness_Transfer` `47.42` and `Problem_Only` `43.45` fell below `Cold_Start` `53.23`) on
  Cross-Precision (`BCIRQ8 v1 → established COMP-1 1-bit`). On the `n = 10` paired-seed test
  (`Arch7d_2M`), `Full_SIM` beats `Harness_Transfer` (`81.71` vs `72.79`, `6/10` wins, `+9.74` source
  retention) while cutting wasted probes on structural trap loci (`Canon-AC`, `mHC`, static `GDN-2`
  gates) by **`2.0–2.6×`**.
- **`SIM-3` (Evolve Split Sizing & Split-Isolation Gate):** Because small Evolve splits (`n = 6` in
  `S10`) exhibit high discrete flip variance (`std = 20.27`, `p = 0.197` despite `+8.92` mean gain),
  production BCIR `SIM` loops require **`>= 30–50` Evolve tasks**, strict Held-Out test isolation,
  and deterministic `bcir.sim.v1` provenance beside `WSP-1` and `P6`.
- **`SIM-4` (`bcir.sim.cig.v2`: Factorized Universal-Core + `TurboRouter` Overlays + `CIG` Graph + Idea-Level Critic):**
  On conflicting sequential multi-regime shifts (`D1 Prose → D2 Structured → D3 ShortPrefix → D4 COMP-1 1-bit`), flat `bcir.sim.v1` cuts evals (`30` vs `48`) but cannot cure monolithic backward forgetting (`8.73` max forgetting). Upgrading to **`bcir.sim.cig.v2`** (shared `universal_core` + per-regime overlays + telemetry-only `CIG` graph + zero-label `TurboRouter` + `0.18 ms` Idea-Level Critic pre-screening) cuts search evals `1.92×` (`25` vs `48`), cuts cold wall `1.75×` (`106.1` vs `185.4 s`), eliminates forgetting (`0.00` Harmony / `0.04` zero-label `TurboRouter` at `93.75%` route accuracy — `213×` forgetting reduction), and achieves **Spearman `ρ = 0.8271`** on unseen `D4 COMP-1` (`Top-3 = 100%` oracle, **`85%` C11 rollouts saved / `6.67×` faster**).

---

## Priority Execution Matrix

| Priority | Slice | Primary Metric Targeted | Status / Dependencies |
|---:|---|---|---|
| **1** | `TRAIN-OPT-1` ($\mu$P + residual init) & `TRAIN-OPT-4` (fast C init / `skip_init`) — **IMPLEMENTED** | Fix 99.8% clip saturation; cut 50M init `15.6s → <0.45s` | `runtime/c/bcir_precision.{h,c}` (`PR #228` `8cc3f23`) |
| **2** | `TRAIN-OPT-5` (`online_softmax=1` `O(T)` LSE tiled attention) — **IMPLEMENTED** | Cut `GQA` `T=1024` prob storage `512.0×` (`512 → 1 MiB`); `10M` `T=512 B=4` arena `829.8 MiB` | `runtime/c/bcir_mixer_ext.{h,c}` (`PR #229` `529f3f2`, `PR #230` `8039838`) |
| **3** | `TRAIN-OPT-2` (causal suffix trimming + masked-target loss) — **IMPLEMENTED** | `2.54×` speedup on padded KV batches; fail-closed all-masked refusal | `runtime/c/bcir_mixer_ext.{h,c}` (ABI 6) |
| **4** | `MIXER-EXT` ABI 6 + `BCIR-Arch7d-10M` (`10.04M` Reference, `1.114M`-Tok Curriculum) — **VERIFIED** | `T=512` test `PPL 4.30`, `4×` zero-shot fixed-target `T=2048` `PPL 4.21`, `2.75 MiB` `T=4K` state, `9.87 MiB` `BCIRQ8 v1` | [BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md](BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md) (`PR #230` `8039838`) |
| **5** | `TRAIN-OPT-6` (`VDPBF16PS`) & `TRAIN-OPT-7` (`Adafactor` `12.0 B/p`, `Q8+BF16Grad` `8.05 B/p`, **`Q8-Muon+BF16Grad` `7.04–7.13 B/p`**) + **Upgrade 1 (`AdaGC`/Kahan/Telemetry)** — **IMPLEMENTED** | Cut `100M/200M` RAM `2.27×` (`688 / 1,401 MiB`); `AdaGC` + `clip=3.0` wins `2/2` seeds & `10M` cont., `0`-bit `BCIROPT1` v2 resume | `runtime/c/bcir_precision.{h,c}`, `bcir_mixer_ext.{h,c}` (`PR #229`, `PR #230`, `PR #232` `616caec`) |
| **6** | `TRAIN-OPT-11` (Layer-Boundary `GDN-2` WY Rematerialization) + `TRAIN-OPT-3` (`10M–200M` Chinchilla & `T>=8K–16K` Decoupled `RoPE-MLA` Continuation) + `Arch-7d` Decode Lowering | Cut `100M/200M` `T=4K` WY cache (`1.44/2.40 GiB`) `6–8×`; guarantee `>=90%` needle recall to `64K–128K`; `BCIRQ8 v2` serve | `arch7d-100m-200m-longctx-study` (`PR #233` `02a5f2e`) & `PR #232` (`616caec`) |
| **7** | `COMP-1` (`BCIRQ8 v2` Q8-Attn + Sub-1-Bit Packed-LUT4 MLP, **`IWI5` Data-Free RMS Restoration** & Scale-Factor QAT) — **IMPLEMENTED** | `~7.0–7.6×` weight cut (`5.0 / 56.2 / 114.1 MiB`); **`IWI5` free recovery: `-0.111` @ `10M`, `-0.173` (`38.5%`) @ `100M`, `-0.321` (`51.4%`) @ `200M`** | `bcir_q8_model.h`, `bcir_ai_kernels.h`, `PR #228`, `PR #230`, `PR #232`, `PR #233` `02a5f2e` |
| **8** | **3-Tier Hybrid Control (`SSP-Live` + `WSP-1..4` + `SIM-1..3`) — EMPIRICALLY VERIFIED** | Tier 1 `SSP-Live` `+10.30` (`0` KL); Tier 2 `L3 NoPE-MLA` `wdown` `+7.45` / `3`-scalar `G1`; Tier 3 `SIM` `+4.2..+47.7` (`5/5` shifts, `1.7%` vs `21.7%` loops) | [BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md](BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md) (`PR #231` `d823c20`) |
| **9** | **7-Upgrade `Arch-7d` Suite (`AdaGC`/Kahan, Echo-Gated Boundary, `FWP-Snapshot`, `COEV-1`, `bcir.sim.cig.v2`+Turbo+Critic, `ES`/Search, `WeightWatcher`/`Tracr`/`IWIBench`) — EMPIRICALLY VERIFIED** | Boundary `+62.12` (`13` scalars); `FWP-Snapshot` `+49.13` (`0.75 MiB`, `96.8%` prefix retention); `COEV-1` `+15.75` (`+0.021` dCE); `CIG` `0.00` forgetting (`1.92×` fewer evals); Critic `ρ=0.827` (`85%` saved) | [BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md) (`PR #232` `616caec`) |
| **10** | **`100M`/`200M` `BCIR-Arch7d` Scaling, `128K` Cache-Occupancy Decode & `64K` Exact Recall-Horizon Suite — EMPIRICALLY VERIFIED** | `100M/200M` beat GQA `-0.77/-3.70` nats & `+18–20%` faster; `4.3–4.5×` faster `64K` & `128K` tiled cache bench (`389/520 MiB`); `128×` `64K` full-stream LM PPL (`+0.0037` nats); `6`-arm NIAH/MQAR cliff | [BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md](BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md) (`PR #233` `02a5f2e`) |
