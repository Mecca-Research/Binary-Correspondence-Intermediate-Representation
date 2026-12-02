# Model Architecture Roadmap: Beyond the Global Wedge (2026-11-21)

> Dated 2026-11-21, non-normative research and build roadmap. Synthesizes all six native-C training
> archives retained in [`Mecca-Research/Modular-AI`](https://github.com/Mecca-Research/Modular-AI)
> under `BCIR Model Training/` (`gp-global`, `wedge-next`, `wedge-integrated`, `wedge-query-qware`,
> `wedge-pr818`, and `BCIR-50M-Study` — 180+ training runs, >140,000 native-C updates, 211+
> SHA-verified checkpoints) and specifies the next architecture candidates to implement, measure,
> and gate on BCIR's native C11 trainer ([`bcir_decoder_train.h`](../../runtime/c/bcir_decoder_train.h),
> [`bcir_tensor.h`](../../runtime/c/bcir_tensor.h)).
>
> Companion documents:
> - Training strategy, kernel, memory, and weight-space optimizations:
>   [BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md](BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md)
> - Prior geometric-head review and runtime optimizations (GEO-0 through §40):
>   [BCIR_GEOMETRIC_HEAD_REVIEW_2026-10-19.md](BCIR_GEOMETRIC_HEAD_REVIEW_2026-10-19.md)
> - Native training acceleration ladder:
>   [BCIR_TRAINING_ACCELERATION_ROADMAP.md](BCIR_TRAINING_ACCELERATION_ROADMAP.md)
> - Small-language-model laboratory and byte-native pipeline:
>   [`training/SLM_ROADMAP.md`](../../training/SLM_ROADMAP.md)
> - Bare-metal C LittleBit / LittleBit-2 sub-1-bit compression study (`COMP-1`):
>   [BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md](BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md)
> - `BCIR-Arch7d-10M` reference build, curriculum & `4×` extrapolation report:
>   [BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md](BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md)
> - Weight-Space Programming, Live State-Space Programming & Self-Improvement Memory (`SIM`) hybrid report:
>   [BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md](BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md)
> - Literature-grounded 7-upgrade `Arch-7d` performance report (`AdaGC`/Kahan, Output-Boundary, `FWP-Snapshot`, Co-Evolution, `CIG`+Turbo, `ES`/Critic, `WeightWatcher`/`Tracr`/`IWIBench`):
>   [BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md)
> - `100M` & `200M` `BCIR-Arch7d` scaling, `128K` cache-occupancy decode & `64K` exact recall-horizon report:
>   [BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md](BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md)

The GEM+ measurement discipline
([BCIR_GEMPLUS_ROADMAP.md §0](BCIR_GEMPLUS_ROADMAP.md#0-the-measurement-discipline-and-why-it-comes-first))
applies to every proposal here: no architecture is promoted on arena size or single-task recall
alone, every new operator carries an independent PyTorch AD reference plus bitwise thread-count
and resume parity, and every capability claim is gated by paired held-out tests and counterfactuals.

---

## 0. Six Structural Laws Established by the Training Archives & Sub-1-Bit Study

The six archives in `Mecca-Research/Modular-AI` (`BCIR Model Training/`) and the companion
bare-metal C LittleBit/LittleBit-2 study
([BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md](BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md))
provide an unusually clean controlled evidence base because every run shares BCIR's deterministic
C11 tensor kernels, fixed random batch hashes, and explicit memory accounting. Six concrete
architectural laws emerge:

1. **Single-vector prefix compression hits a hard write-side associative-binding wall.**
   In `wedge-integrated`, `wedge-query-qware`, and `wedge-pr818`, the rank-22 unweighted prefix sum
   $v_t = (\sum_{j<t} z_j)/\sqrt{\max(t,1)}$ fails even **single-pair** key-value retrieval
   (`5.34%` global, `5.53%` query-contracted vs `100.00%` native `attention32`; chance is `6.25%`)
   and scores `0.00%` prediction change on 4-pair `value_swap` counterfactuals. Adding the
   query-plane interior product $c_j = \sum_i q_i P_{ij}$ lifts ordered recall at $T=2048$ from
   `69.27%` to `89.06%` (and `95.31%` in BF16), and raises `query_change` sensitivity from
   `19.01%` to `31.64%`, yet leaves 4-pair accuracy at `7.29%` (`0.13%` both-correct). Two
   structural causes explain this:
   - *Unselective write*: sparse 3-token triples `(258, key, value)` drown in 64–256 random filler
     tokens because the prefix sum has no learned input-dependent write gate and no local
     adjacency convolution to bind `(key, value)` before aggregation.
   - *Lossy readout*: normalized $c = q^\top P = (v - \langle q,v\rangle q)/\|v - \langle q,v\rangle q\|$
     discards the parallel dot-product projection $\langle q,v\rangle$ and prefix norm $\|v\|$, and
     reuses $W_{\text{reduce}}$ instead of an independent query projector.
2. **Static local/global mixing trades language against long-range recall.**
   Pure global wedge worsens WikiText-2 byte CE by `+0.29` nats relative to attention (`2.4568` vs
   `2.1628` in `gp-global`; `2.4544` vs `2.1540` in `wedge-integrated`). A parameter-free 50/50
   local/global prefix blend closes `78–85%` of that language gap (`2.2203–2.2310`) but collapses
   $T=1024$ recall from `82.03%` down to `44.79%` (`wedge-next`). Language locality and long-range
   memory must live on **separate, gated or interleaved channels**, not a fixed equal average.
3. **Position encoding must match the mixer's algebraic structure.**
   Applying RoPE inside an additive global prefix sum causes destructive phase interference across
   sequence lengths (`gp-global`: $T=1024$ recall `3.65%` with RoPE vs `85.16%` without RoPE,
   `96.09%` with variable-length training). Conversely, attention needs positional structure for
   local order. Global compressed states should be **position-free (NoPE) or decay-gated**, while
   local/exact attention carries decoupled positional embeddings.
4. **Dense projections dominate runtime (Amdahl ceiling), and thinning the mixer hurts extrapolation.**
   At `B1/T1024` (`wedge-next/results/profile-1thread.json`), dense linear GEMMs take **70.9%** of
   1-thread step time (`59.6%` at 4 threads), while wedge geometry plus scans take only **7.04%**
   (1T) / **13.16%** (4T) — capping infinitely fast geometry at `1.076×` (1T) / `1.152×` (4T).
   Meanwhile, thinning the wedge readout via `Q=32` Tucker factorization (`lowrank32`), product
   subspaces (`multi12`), or post-training SVD (`Q=32/64`) cuts $T=1024$ recall from `82–88%` to
   `18–65%` and can even *increase* the activation arena (`lowrank32_budget`: `32.06 MiB` vs
   `29.36 MiB`). Next architectures must cast their **core mixing FLOPs into BCIR's blocked GEMM
   engines** (`kblock` / `bf16` AMX & AVX-512) rather than relying on scalar serial scans.
5. **Active-parameter scaling without sparsity or patching hits CPU compute and persistent-state walls.**
   In `BCIR-50M-Study`, `wide50m` (`50.54M` params, 8L, $d=768$) runs cleanly in native C (`440 tok/s`
   on 2 threads, `877.5 MiB` buffers), with `wide10m` (`9.84M`, 4L, $d=512$) beating deeper
   `reference10m` (`6L, d=384`) on quality, speed, and buffers. However, `771.25 MiB` (**87.9%**)
   of `wide50m` memory is persistent FP32 state (`16 B/param`), raw UTF-8 byte context $T=64$ spans
   only ~12 words, and Experiment B showed individual `wide50m` MLP columns can be amplified
   `256×` with `-0.000045` CE impact — signaling high MLP activation sparsity that conditional
   compute (MoE) or byte-latent patching can exploit.
6. **Sub-1-bit latent matrix factorization is a wide-MLP deployment multiplier, not a narrow-model
   or training replacement.**
   Native-C evaluation of LittleBit / LittleBit-2 (`BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md`)
   establishes four quantitative boundaries: (a) FP16 multi-scale vectors impose a hard
   $32(1/d_{\text{in}} + 1/d_{\text{out}})$ floor (`0.425 BPW` at $d=128$, `0.313 BPW` on 4:1 GQA
   `K/V` at $d=512$), restricting extreme sub-1-bit gains to wide layers ($d \ge 512$); (b) at
   $d=512$, Joint-ITQ 2-path Residual reaches `7.32` PPL at `0.545 BPW` (`+0.032` nats vs `7.09`
   FP32) and beats matched-byte low-rank FP16 (`11.78` PPL) by `>4` PPL, while zero-shot PTQ breaks
   attention circuits (`0.0–9.4%` `kv_single`) yet spares SwiGLU MLPs (`100.0%` zero-shot);
   (c) exact 1.0-bit/weight 2-nibbles-per-byte AVX-512 LUT4 (`_mm512_permutexvar_ps`) accelerates
   `N=1` decode by `18.1×` (`wide50m 0.30b`) to `224.5×` (`70B 0.10b`) over FP16 (`14.9–130×` over
   Q8 g32), while batched prefill (`packed1b_LUT4_mb4`) beats dense `BCIR FP32` through `N=256` and
   has a shape- and backend-dependent crossover against unpacked `LowRank-FP32` (`N≈64–128` on
   `wide512`/`wide50m 0.30b`, `N>128–256` on `wide50m 0.55b` and `Llama2-7B`); and (d) QAT+KD
   imposes a `2.0–3.1×` training-step slowdown and `1.63×` RAM tax, keeping it strictly
   post-training.

---

## 1. Prerequisite Infrastructure: Pluggable Sequence-Mixer ABI (`MIXER-EXT`, ABI 6) — **IMPLEMENTED**

All five `wedge-*` archives had to perform textual C source grafting onto `bcir_decoder_train.c`
because [`bcir_decoder_spec`](../../runtime/c/bcir_decoder_train.h) is hardwired to uniform causal
GQA across every layer. BCIR now ships the production ISO C11, zero-hot-path-allocation ABI 6
sequence-mixer runtime in [`runtime/c/bcir_mixer_ext.h`](../../runtime/c/bcir_mixer_ext.h),
[`runtime/c/bcir_mixer_ext.c`](../../runtime/c/bcir_mixer_ext.c),
[`runtime/c/bcir_precision.h`](../../runtime/c/bcir_precision.h),
[`runtime/c/bcir_precision.c`](../../runtime/c/bcir_precision.c), and
[`bcir/hosted/models/mixer_ext.py`](../../bcir/hosted/models/mixer_ext.py) (preserving ABI 5
[`bcir_decoder_train.c`](../../runtime/c/bcir_decoder_train.c) untouched):

- **Per-layer mixer kind table** (`uint32_t layer_mixer[64]` in `bcir_ext_spec`, defaulting to all
  `BCIR_MIXER_GQA = 0`):
  - `BCIR_MIXER_GQA = 0`: causal GQA (materialized or `TRAIN-OPT-5` `online_softmax=1` `O(T)` LSE tiled attention).
  - `BCIR_MIXER_SWA = 1`: sliding-window causal GQA with window $W$ (`O(B H T W)` probs/scratch).
  - `BCIR_MIXER_DELTANET = 2`: chunkwise gated delta-rule associative memory (`Arch-1`, FP64 WY solve).
  - `BCIR_MIXER_KDA = 3`: Kimi Delta Attention (`arXiv:2510.26692`, channel-wise $\mathrm{Diag}(\alpha_t)$ low-rank decay + per-head RMSNorm, FP64 WY solve).
  - `BCIR_MIXER_MLA = 4`: multi-head latent attention with decoupled RoPE or NoPE + absorbed decode (`Arch-4`, optional `online_softmax=1`).
  - `BCIR_MIXER_GDN2 = 5`: Gated DeltaNet-2 (`arXiv:2605.22791v2`, channel-wise $\mathrm{Diag}(\alpha_t)$ + decoupled channel-wise erase $b_t$ & write $w_t$, FP64 WY solve).
- **Orthogonal architectural toggles (default `0`):** `gate_mode` (`G1` SDPA output sigmoid gate, `arXiv:2505.06708`), `qk_norm`, `canon_mode` (`Canon-A/C` causal `conv1d k=4`, `arXiv:2512.17351v2`), `mhc_streams` (`C=2, 4` DeepSeek `mHC` Sinkhorn-Knopp Birkhoff doubly-stochastic residual streams, `arXiv:2512.24880v2`), and `online_softmax` (`TRAIN-OPT-5`).
- **Gate 0 verification (`runtime/c/test_mixer_ext.c`, `tools/c/sections/mixer_ext.sh`, `bcir/tests/test_mixer_ext.py`):** Verified across all 9 finite-difference AD suites (up to 53 tensors), FP64 WY vs token recurrence (`<= 3.55e-15`), MLA absorbed decode (`<= 2.05e-8`), Sinkhorn-Knopp Birkhoff doubly-stochastic constraints, `0` bit drift `1T == 2T` across all 7 optimizers, and zero leaks under Clang 23 ASan+UBSan.

---

## 2. Architecture Build Proposals & Beyond-the-List Production Winner (`Arch-1..7`)

The global wedge was one geometric point in a much broader design space of sub-quadratic,
hybrid, and hardware-sympathetic sequence models. The candidates below include the original six
roadmap families plus **`Arch-7` (`GDN-2 + G1-NoPE-MLA + Canon-AC + DeepSeek mHC`)**, which goes
beyond the original list and established the new #1 empirical result across both `wide10m` and the
`1.024M`-token `T=256` long-horizon pilot:

### Summary Comparison Matrix

| ID | Architecture | Primary Gap Solved | Core Mixing Complexity (Train / Infer State) | Fits BCIR Blocked GEMM / AMX? | Status & Target Scale |
|---|---|---|---|---|---|
| **Arch-7** | **Hybrid `GDN-2` + `G1-NoPE/RoPE-MLA` + `Canon-AC` + `mHC`** (`BCIR-Arch7d`) | **#1 overall (`wide10m` `9.51` PPL, `1.024M` pilot `4.81` PPL w/ Q8-Muon, `100M/200M` `-0.77/-3.70` nats vs GQA)**; `4.5×` faster `64K` & `7.8×` smaller `128K` state | $O(B T (d^2 + C d))$ / `3.75 MiB` @ 4k (`10M`) | **Yes (WY GEMMs + `online_softmax`)** | **IMPLEMENTED (ABI 6)** · 1M → 10M → 100M → 200M |
| **Arch-1** | **Chunkwise Gated DeltaNet** (`BCIR-DeltaNet`) | Write-side KV binding, filler suppression, `0.00 MiB` KV cache | $O(B T (d^2 + C d))$ / $O(h d_k d_v)$ fixed | **Yes (>90% GEMM via WY chunks)** | **IMPLEMENTED (ABI 6)** · 526k → 10M → 50M |
| **Arch-2** | **Hybrid DeltaNet/SWA + Global Attn** (`BCIR-Hybrid-DN+GQA` / `SWA`) | Local LM vs global recall trade-off without 50/50 interference | $O(B T (W d + d^2))$ / `4.75 MiB` @ 4k | **Yes (SWA/DeltaNet + GQA)** | **IMPLEMENTED (ABI 6)** · 526k → 10M → 50M |
| **Arch-3** | **Write-Gated Keyed-Wedge** (Sym + Antisym Bilinear Memory) | Repairs all 3 geometric flaws of `wedge-query-qware` | $O(B T (d^2 + C r^2))$ / $O(h r^2)$ fixed | **Yes (chunked $K^\top V$ GEMMs)** | **P1 (Geometric)** · 526k → 10M |
| **Arch-4** | **Multi-Head Latent Attention** (`BCIR-MLA`, Decoupled RoPE / NoPE) | Exact attention quality with 1.6–3.2× smaller KV cache & NoPE content | $O(B T^2 d_h)$ / $O(T (d_c + d_R))$ | **Yes (`online_softmax` / absorbed)** | **IMPLEMENTED (ABI 6)** · 10M → 50M |
| **Arch-5** | **Byte-Latent Patch Decoder** (`BCIR-BLT`) | 4× effective byte context & 16× less core attention FLOPs | Core runs at $T/4$ latent patches | **Yes (standard GQA/SWA core)** | **P1 (Byte/SLM)** · 10M → 50M |
| **Arch-6** | **Deterministic Fixed-Capacity Sparse SwiGLU MoE** (`BCIR-MoE`) | 50M capacity at ~15M active FLOPs/token; exploits MLP sparsity | Active FLOPs ~30% of dense 50M | **Yes (static expert GEMM groups)** | **P2 (Scale)** · 50M total / 15M active |

---

### Arch-1: Chunkwise Gated DeltaNet (`BCIR-DeltaNet`) — *P0 Associative-Memory Candidate*

**Motivation:** Directly cures the exact write-side failure diagnosed in `wedge-query-qware` §4 and
`wedge-pr818` §6.1 while retaining linear $O(T)$ training memory and fixed-size streaming state.

**Equations (per head $h$, head dimensions $d_k, d_v$):**
1. **Short local causal convolution (`k=4`) before mixing** (captures adjacent `(258, key, value)`
   triples and local byte n-grams — only $4 \cdot d$ params/layer):
   $$\tilde q_t, \tilde k_t, \tilde v_t = \mathrm{SiLU}\!\left(\mathrm{CausalConv1D}_{k=4}(W_q h_t, W_k h_t, W_v h_t)\right)$$
   $$q_t = \frac{\tilde q_t}{\max(\|\tilde q_t\|_2, 10^{-6})}, \qquad k_t = \frac{\tilde k_t}{\max(\|\tilde k_t\|_2, 10^{-6})}$$
   *(Unit $L_2$ normalization on $q_t, k_t$ guarantees $\beta_t k_t k_t^\top$ has spectral radius $\le \beta_t$, preventing state explosion without wedge Gram-determinant cancellation.)*
2. **Input-dependent decay $\alpha_t \in (0,1)$ and write/erase strength $\beta_t \in (0, 2)$**
   (Householder reflection regime $\beta_t \in (0,2)$ enables exact key-value overwriting and state
   rotation, while $\beta_t \to 0$ suppresses filler tokens):
   $$\alpha_t = \sigma(W_\alpha h_t + b_\alpha), \qquad \beta_t = 2\,\sigma(W_\beta h_t + b_\beta)$$
3. **Gated Delta-Rule matrix recurrence** on associative state $S_t \in \mathbb{R}^{d_k \times d_v}$:
   $$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t k_t v_t^\top = \alpha_t S_{t-1} + \beta_t k_t \left(v_t^\top - k_t^\top S_{t-1}\right), \qquad o_t = S_t^\top q_t$$
   followed by per-head RMSNorm and an output SwiGLU/sigmoid gate $m_t = W_o(\mathrm{SiLU}(W_g h_t) \odot \mathrm{RMSNorm}(o_t))$.

**BCIR Native C Lowering (WY Chunkwise Parallel Form, chunk size $C = 32$ or $64$):**
- Partition $T$ into $T/C$ chunks of $C=32$ tokens (matching `BCIR_MM_BF16_BLOCK = 32` and AVX-512
  16-lane tiling!).
- Within each chunk, solve the tiny $32\times 32$ strictly lower-triangular WY system
  $T_{\text{wy}} = (I + \mathrm{strictLower}(\mathrm{diag}(\beta)\,(K K^\top \odot \Gamma)))^{-1}$
  in FP64 (guarantees exact conditioning, deterministic forward-substitution in $O(C^2)$ per head,
  zero matrix-inversion instability).
- Compute pseudo-values $U = T_{\text{wy}}(\mathrm{diag}(\beta) V)$ and keys $W = T_{\text{wy}}(\mathrm{diag}(\beta\gamma) K)$, then update inter-chunk state via **two standard blocked GEMMs** (`bcir_tensor_mm_kblock_pool` / `bcir_tensor_mm_bf16_pool`):
  $$S_{[c+1]} = \Gamma_c S_{[c]} + K_{[c]}^\top \left(U_{[c]} - W_{[c]} S_{[c]}\right), \qquad O_{[c]} = (Q_{[c]} K_{[c]}^\top \odot M_{\text{causal}})\left(U_{[c]} - W_{[c]} S_{[c]}\right) + Q_{[c]} S_{[c]}$$
- **Why this fits BCIR dramatically better than `gp-global`:** Over **90%** of mixer FLOPs run inside
  BCIR's existing AVX-512 / AMX `kblock` and `bf16` GEMM kernels; parallelization spans `(B, H)`
  even at `B = 1` (fixing `wedge-next`'s 1.21× serial-scan ceiling); training caches only chunk
  boundary states $S_{[c]}$ (`O(B H (T/C) d_k d_v)` — **8× smaller** than per-token states and
  trivially recomputable under `REMAT`!).

**Matched Test Recipes:**
- **526k parity test:** $L=3, d=128, h=4, d_k=d_v=32, d_{\text{ff}}=248$ (matched to `525,696` ±0.5%; fixed streaming state = **$16\text{ KiB/layer}$** vs `78.5 MiB` attention training arena at $T=1024$).
- **10M & 50M scale tests:** matched directly to `wide10m` ($L=4, d=512, h=8, d_k=d_v=64$, `128 KiB/layer` state) and `wide50m` ($L=8, d=768, h=12, d_k=d_v=64$, `192 KiB/layer` state).

**Falsifiable GO/STOP Gate:** Must achieve **`kv_single >= 99%`**, **4-pair `kv_curriculum >= 80%`**,
**`value_swap` both-correct `>= 75%`**, **ordered $T=2048 \ge 92\%$**, and **WikiText-2 byte CE
$\le 2.17$** at the 526k matched 32 MiB budget (beating both `query_full` and `attention32` on the
4-pair binding suite).

**Initial Bare-Metal C11 Gate Evidence ([BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md) §5):**
Implemented with FP64 chunkwise WY solve ($C=16$, `0.000e+00` max abs diff vs token-by-token
recurrence, exact adjoint passing finite-diff AD, `0` bit diffs 1T vs 2T). On `wide10m` raw-byte
WikiText-2 (`160` steps, 2 seeds, `mup_v1`), `Arch-1 DeltaNet` reaches **`9.35` PPL (`2.2354` CE,
`-0.1386` nats vs `GQA_Full` `10.74`)** with **`0.00 MiB` KV cache** (`0.50 MiB` constant $O(1)$
state) and retains **`44.0%`** accuracy past the `W=16` filler horizon (`3.8×` `SWA_Only` `11.5%`,
`2.5×` `GQA_Full` `17.4%`) in the multi-query phase-transition probe. `BCIRQ8_Uniform` transfers
cleanly (`Delta CE = -0.0001`), while zero-QAT `COMP-1` PTQ incurs `+1.266` nats (requiring QAT).

---

### Arch-2: Interleaved Sliding-Window GQA + Global Associative Mixer (`BCIR-Hybrid-SWA`) — *P0 Production-Scale Candidate*

**Motivation:** `wedge-next` and `wedge-integrated` proved that exact local attention dominates
byte/token language modeling (`2.15–2.17` vs `2.45`), while full quadratic causal attention blows
up activation memory at long contexts (`78.5 MiB` at 526k B1/T1024; `1.50 GiB` of probs alone at
50M B4/T2048). Interleaving **Sliding-Window Attention (SWA)** with **Global Associative Memory**
(following the Jamba / Samba / Qwen3-Next / Gemma-3 hybrid pattern) resolves both bottlenecks at
once without the static 50/50 interference that crippled `wedge-next`'s equal hybrid.

**Layer Schedule (parameter-matched to `wide10m` and `wide50m`):**
- **4-layer (`wide10m` scale, 3:1 schedule):** `[SWA(W=128), SWA(W=128), DeltaNet(NoPE), SWA(W=128)]`
  (ablation control: replace `DeltaNet` at layer 2 with 1 Full-GQA(NoPE) layer).
- **8-layer (`wide50m` scale, 3:1 schedule):** `[SWA, SWA, DeltaNet, SWA, SWA, SWA, DeltaNet, SWA]`
  (or `[SWA, DeltaNet] × 4`, 1:1 schedule, compared at identical parameter & wall-time budget).
- **12-layer (`deep50m` scale):** 3:1 `[SWA, SWA, SWA, DeltaNet] × 3`.

**Exact Memory Win (Sliding-Window Kernel `BCIR_DT_MIXER_SWA`):**
- A banded causal window of width $W \in \{64, 128\}$ (multiple of 32 for `BF16-ATTN` & `P-BANDS`)
  stores only $B \cdot H \cdot T \cdot W$ probabilities instead of $B \cdot H \cdot T^2$.
- At `wide50m` ($L=8, H=12$) with `B=4, T=2048`:
  - Full attention probs (all 8 layers): $8 \times 4 \times 12 \times 2048^2 \times 4\text{ B} = \mathbf{6.00\text{ GiB}}$ (exceeds the 4 GiB native admission cap!).
  - 6 SWA($W=128$) + 2 DeltaNet($C=32$) layers: $6 \times 4 \times 12 \times 2048 \times 128 \times 4\text{ B} + 2 \times 4 \times 12 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{288\text{ MiB} + 96\text{ MiB} = 384\text{ MiB}}$ — a **15.6× reduction** in mixer activation storage with zero accuracy penalty on local syntax and full global recall via the DeltaNet layers!
- Uses RoPE on SWA layers (strictly within window $W$, where RoPE never extrapolates out of
  distribution!) and **NoPE on DeltaNet / periodic global layers** (directly leveraging `gp-global`'s
  position-ablation discovery).

**Falsifiable GO/STOP Gate:** At 526k and 10M/50M scales, must **match or beat** full-GQA WikiText-2
CE at $T=64$ and $T=512$, beat full-GQA on `T=1024/2048` ordered & KV recall, and fit `B4/T2048`
training inside the 4 GiB native buffer budget at 50M without falling below `0.85×` full-GQA step
speed at $T=256$.

**Initial Bare-Metal C11 Gate Evidence ([BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md) §5):**
Two 3:1 hybrid schedules were benchmarked on `wide10m` (`160` steps, 2 seeds, `mup_v1`):
- **`Arch-2 Hybrid-DN+GQA` (`3× DeltaNet + 1× Full GQA`):** #1 overall quality at **`9.26` PPL
  (`2.2257` CE, `-0.1483` nats / `-13.8%` PPL vs `GQA_Full` `10.74`)**, highest 6-pair length
  extrapolation (`33.6%`), `2.2×` higher long-filler retention than `SWA_Only` (`25.8%` vs `11.5%`),
  and `3.36×` smaller `T=4096` state (`2.00 MiB` KV + `0.38 MiB` recurrent vs `8.00 MiB` GQA).
- **`Arch-2 Hybrid-SWA` (`3× SWA + 1× Full GQA`):** beats `GQA_Full` on both seeds (`10.65` vs
  `10.74` PPL) at faster step time (`157.3` vs `159.6 ms/step`), cuts `T=4096` KV cache `3.90×`
  (`2.05 MiB`), and composes with `COMP-1` for an `8.72×` total `T=4096` deploy cut (`45.26 → 5.19 MiB`).
*(These initial gates use `40.96k` tokens and still require Tier M/L `>= 10M`-token G5 qualification.)*

---

### Arch-3: Write-Gated Keyed-Wedge (`Keyed-Wedge` — Symmetric + Antisymmetric Bilinear Memory) — *P1 Geometric Evolution*

**Motivation:** Before retiring or superseding the Grassmann/Plücker line of research, isolate
whether **exterior-product (antisymmetric) algebra** genuinely adds value over plain symmetric
linear attention *once the write-side bottleneck and lossy normalization are fixed*.

**Three Targeted Repairs to `wedge-query-qware`:**
1. **Local adjacency conv (`k=4`) + learned write gate $w_t = \sigma(W_w h_t)$ + exponential decay
   $\gamma_t = \sigma(W_\gamma h_t + b_\gamma)$:** replaces the unweighted prefix sum so filler
   tokens receive $w_t \approx 0$ and adjacent `(key, value)` pairs enter the write path together.
2. **Matrix-valued bilinear state decomposed into symmetric and antisymmetric (2-form) parts**
   ($r = 24$ per head, $h=2$ or single head $r=32$):
   $$M_t = \gamma_t M_{t-1} + w_t (k_t \otimes v_t) = M_t^{\text{sym}} + M_t^{\text{wedge}}$$
   $$M_t^{\text{sym}} = \gamma_t M_{t-1}^{\text{sym}} + \tfrac{w_t}{2}(k_t v_t^\top + v_t k_t^\top), \qquad M_t^{\text{wedge}} = \gamma_t M_{t-1}^{\text{wedge}} + \tfrac{w_t}{2}(k_t \wedge v_t)$$
   Notice that $M_t^{\text{wedge}}$ is a **general (higher-rank) multivector / 2-form** in
   $\bigwedge^2 \mathbb{R}^r$, NOT restricted to a single rank-2 decomposable plane! It can
   simultaneously store up to $\lfloor r/2 \rfloor$ orthogonal oriented pairs without collapsing
   them into one plane.
3. **Independent query projector $q_t = W_q h_t$ contracting BOTH channels without unit-norm
   cancellation:**
   $$c_t^{\text{sym}} = M_t^{\text{sym}} q_t, \qquad c_t^{\text{wedge}} = (M_t^{\text{wedge}})^\top q_t, \qquad g_t = W_{\text{sym}}\,\mathrm{RMSNorm}(c_t^{\text{sym}}) + W_{\text{wedge}}\,\mathrm{RMSNorm}(c_t^{\text{wedge}})$$
   Using $\mathrm{RMSNorm}$ on the contracted output vector $c_t \in \mathbb{R}^r$ instead of
   dividing $u \wedge v$ by $\max(\|u \wedge v\|, 10^{-6})$ **completely eliminates**:
   - the `global_core.h` $10^6$ clamped-norm gradient spike (`344k–595k` norm blowup),
   - the FP32 common-mode cancellation floor (`0.0262` L2 distortion), and
   - the loss of $\langle q, k \rangle$ parallel alignment and prefix magnitude.

**Controlled Scientific Ablation (same params, data, seeds, optimizer):**
Compare three toggles on the exact same `kv_single`, `kv_curriculum`, `value_swap`, `ordered`,
and WikiText-2 suite: (a) **symmetric-only** ($M^{\text{sym}}$), (b) **wedge-only**
($M^{\text{wedge}}$), and (c) **combined** ($M^{\text{sym}} + M^{\text{wedge}}$). This settles
definitively whether antisymmetric 2-forms improve order-sensitive retrieval and swap resistance
over symmetric linear attention when both have proper write gates.

---

### Arch-4: Multi-Head Latent Attention (`BCIR-MLA`, Low-Rank KV + Decoupled RoPE) — *P1 Exact-Attention Compressor*

**Motivation:** For workloads requiring exact quadratic attention (no recurrent compression loss at
all), KV-cache size and memory bandwidth dominate long-context inference (`bcir_decode.c`) and
activation storage. `BCIR-50M-Study` already validated GQA (`3:1` on `wide50m`, `5:1` on `deep50m`).
Multi-Head Latent Attention pushes compression further while applying `gp-global`'s positional
finding directly to exact attention.

**Equations:**
- Compress hidden state into a single shared KV latent $c_t^{KV} = W_{DKV} h_t \in \mathbb{R}^{d_c}$
  (e.g., $d_c = 128$ at `wide50m` $d=768$ — **6× smaller** than full $K, V$, **2× smaller** than
  4-KV-head GQA!) and up-project content keys/values $k_t^C = W_{UK} c_t^{KV}$, $v_t^C = W_{UV} c_t^{KV}$.
- **Decoupled RoPE**: carry position strictly on a small shared RoPE key $k_t^R = \mathrm{RoPE}(W_{KR} h_t) \in \mathbb{R}^{d_R}$ ($d_R = 32$) and per-head RoPE queries $q_{t,h}^R = \mathrm{RoPE}(W_{QR,h} h_t)$, concatenating $q_{t,h} = [q_{t,h}^C; q_{t,h}^R]$ and $k_{t,h} = [k_{t,h}^C; k_t^R]$.
- **Inference weight absorption in `bcir_decode.c`:** At decode time, $W_{UK}$ absorbs into $W_Q$
  and $W_{UV}$ absorbs into $W_O$, so the decoder caches ONLY `[c_t^{KV}; k_t^R]` (`160` floats/token/layer
  at 50M vs `512` floats for 4-KV-head GQA — **3.2× smaller KV cache** and **3.2× less KV DRAM
  bandwidth** during autoregressive Q8/FP32 generation!).

**BCIR Integration:** Reuses BCIR's existing `bcir_tensor_mm_kblock_pool`, `bcir_tensor_rope_table_pool`
(over $d_R$ only), `bcir_tensor_attention_contract_variant_scan_ws_pool` (`ATT-CONTIG` / `P-BANDS` /
`BF16-ATTN`), and upcoming tiled online-softmax training attention (`TRAIN-OPT-5`).

**Why `BCIR-MLA` strictly supersedes LittleBit latent KV caching:** The LittleBit study
([BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md](BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md) §2)
proved that caching binary-factorized pre-up-projection KV latents *expands* KV cache under GQA +
2-path Residual + `kv_factor=4` (`0.89×` on `wide50m`, `0.61×` on `Llama3-8B`, `0.55×` on
`Llama2-70B` at `0.55 BPW`) and cannot commute with post-projection RoPE. `BCIR-MLA` solves exact
KV compression cleanly via decoupled RoPE and weight absorption with zero sub-1-bit attention
degradation.

**Initial Bare-Metal C11 Gate Evidence ([BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md) §5):**
Verified absorbed decode vs unabsorbed attention to `2.067e-08` (`4.02e-7` whole-model prefill vs
streaming decode) and finite-diff AD across all 28 MLA tensors. On `wide10m` (`160` steps, 2 seeds),
`Arch-4 MLA` (`dc=128, dr=32`) cuts exact global-context `T=4096` KV cache `1.60×` vs 4:1 GQA
(`8.00 → 5.00 MiB`, scaling to `3.20×` vs 3:1 GQA at `50M`), composes orthogonally with `BCIRQ8`
(`15.64 MiB`, `Delta CE = +0.0001`) and `COMP-1` (`8.98 MiB`, `5.07×` total reduction vs FP32), and
beats `GQA_Full` on 6-pair length extrapolation (`30.5%` vs `27.2%`).

---

### Arch-5: Byte-Latent Patch Decoder (`BCIR-BLT`) — *P1 Byte-Native Scale Multiplier*

**Motivation:** Every study in `Modular-AI` trained directly on raw UTF-8 bytes (260-token vocab).
In `BCIR-50M-Study`, training `wide50m` at `T = 64` raw bytes gave the 50.5M model only ~12 English
words per sequence while spending 50.5M parameter multiplications on every single ASCII character!
Meanwhile, [`training/SLM_ROADMAP.md`](../../training/SLM_ROADMAP.md) §3.6 (`SLM-7b`) already
identifies grapheme/byte-native patching as the alternative to BPE.

**Architecture (3-stage hierarchical decoder, 100% deterministic C11):**
1. **Local Byte Encoder (1 lightweight layer, $d_{\text{byte}} = 256$, SWA $W=32$ or `conv1d`):**
   Processes raw bytes $x_{0..T-1}$ and pools fixed **4-byte patches** (Stage 1: deterministic, static
   shape $T_p = T/4$, zero ragged dynamic allocation!) — or Stage 2 **grapheme/delimiter-aligned
   patches** bounded to max patch length $P_{\max}=8$ using Unicode UAX #29 boundaries from UC-6 —
   into patch embeddings $e_0, \dots, e_{T_p - 1} \in \mathbb{R}^{d_{\text{core}}}$.
2. **Deep Latent Core (`wide10m` or `wide50m`, GQA or Arch-2 Hybrid-SWA):**
   Runs on $T_p = T/4$ latent patches! For `T = 256` raw bytes, the 50M core executes only
   **$T_p = 64$ steps** — **4× higher byte throughput/second** and **16× lower quadratic attention
   cost** than running `wide50m` at raw byte length `256`!
3. **Local Byte Decoder (1 lightweight causal cross-patch/SWA layer, $d_{\text{byte}} = 256$):**
   Conditions on the causal previous patch representation $z_{\lfloor t/4 \rfloor - 1}$ plus the
   preceding bytes within the current patch to predict the next raw UTF-8 byte `0..255`.

**Why this matters for BCIR:** Eliminates BPE tokenizer dependency while making 50M byte-level
training 3–4× faster in bytes/sec on CPU, and feeds directly into `SLM-7b` once Unicode UAX #29
segmentation lands.

**Falsifiable GO/STOP Gate:** Matched to `wide10m` and `wide50m` on **equal wall-clock training
time** AND **equal raw training bytes** over WikiText-2 raw bytes at $T=256$ and $T=512$; must
achieve strictly lower test bits-per-byte (BPB) at equal wall time with zero tokenizer artifacts.

---

### Arch-6: Deterministic Fixed-Capacity Sparse SwiGLU MoE (`BCIR-MoE`) — *P2 Compute-Sparse 50M+ Scaling*

**Motivation:** Three direct empirical signals:
- Dense `wide50m` took **4.75× longer** per token than `wide10m` (`440` vs `2,091 tok/s`), because
  every token multiplied all 50.54M weights (`BCIR-50M-Study`).
- In Experiment B, multiplying an entire middle-layer `wide50m` `down_proj` column by `256×` moved
  test CE by `-0.000045` nats (0.26% top-1 flips), confirming massive token-level MLP sparsity.
- In [BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md](BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md) §4.2,
  SwiGLU MLP layers absorbed sub-1-bit factorization with **100.0% zero-shot `kv_single` circuit
  retention** (while attention collapsed to `9.4%`). Because routed experts are `>80%` of `BCIR-MoE`
  total bytes, pairing `Arch-6` with `COMP-1` post-training expert compression directly removes MoE's
  cold-expert DRAM footprint bottleneck at decode time.

**BCIR-Safe Deterministic MoE Design (Zero Heap, Bit-Exact Across Thread Counts):**
- Replace each dense SwiGLU MLP ($d_{\text{ff}} = 2048$ in `wide50m`) with **1 shared always-on
  expert** ($d_{\text{ff,shared}} = 512$) + **$E = 8$ routed experts** ($d_{\text{ff,exp}} = 512$ each,
  top-$k = 2$ active per token $\Rightarrow$ total active $d_{\text{ff}} = 1536$, or $E=8$, $d_{\text{ff,exp}}=384$,
  top-2 + shared `384` $\Rightarrow$ ~**16–20M active params** out of **~50M total params**!).
- **Static Fixed-Capacity Buffer Contract (`capacity = ceil(factor * k * B * T / E)`, `factor = 1.25`,
  rounded up to multiple of 32 for `BF16-PANELS`!):**
  - Pre-allocate exact static token-dispatch buffers in the activation arena (`E × capacity × d`);
    no dynamic allocation, 100% compatible with BCIR's `place_by_lifetime` static solver and
    `bcir_decoder_make_plan`!
  - Deterministic tie-breaking by ascending expert index and token index guarantees bit-identical
    routing across 1..N threads.
  - Aux-loss-free bias load balancing (updating per-expert router bias outside AdamW gradients on
    fixed step cadence) avoids auxiliary-loss gradient interference.
  - Each expert's SwiGLU runs as a standard batched `bcir_tensor_mm_kblock_pool` / `bf16` call over
    `(capacity, d_ff_exp, d)` — preserving full AVX-512 / AMX vector efficiency!

**Falsifiable GO/STOP Gate:** Compare **50M-total / 16M-active `BCIR-MoE`** against dense `wide10m`
and dense `wide50m` at **equal wall-clock time** and **equal training tokens** (≥10M tokens); must
beat dense `wide50m` by **$\ge 2.2\times$ tokens/sec** while achieving lower held-out CE than
`wide10m` at matched active FLOPs (tracking expert load-balance utilization $\ge 85\%$).

---

### Deployment Compression Track (`COMP-1`): Hybrid Q8-Attention + Sub-1-Bit Joint-ITQ Packed-LUT4 MLP

**Motivation ([BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md](BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md)):**
Standard `BCIRQ8 v1` (`bcir/frontends/models/weights_io.py` ->
`bcir/kbcir/quantize.py:quantize_per_group` -> `runtime/c/bcir_q8_model.h`, `8.50 BPW`) reconstructs
weights as $\hat{w} = q \cdot 2^e$ with bounded rounding error $|w - \hat{w}| \le 2^{e-1}$ (absent
clipping). It is **deterministic lossy quantization with measured quality retention and bounded
weight reconstruction error**, not exact FP32 preservation. On the tested BCIR checkpoints it
exhibited near-lossless retention (`wide512` `6.165M`: `7.0906` vs `7.0906` PPL at `0.0080`
relative weight Frobenius error; `wedge128` `0.526M`: `9.2115` vs `9.2111` LM PPL and `100.0%`
zero-shot `kv_single`/`ordered`/`value_swap` recall at `0.0078` relative weight Frobenius error,
while `kv_curriculum_4pair` `in_cand` shifted `99.2% → 98.4%`). Because that retention is
checkpoint-specific, `BCIRQ8` remains the default for narrow models ($d < 512$) and attention layers
**subject to per-checkpoint qualification**. For wide models ($d \ge 512$ — `wide10m`, `wide50m`,
`BCIR-MoE`, and ingested 1B–70B checkpoints), SwiGLU MLP weights represent `67–85%` of projection
bytes and dominate autoregressive decode DRAM traffic while tolerating extreme sub-1-bit latent
factorization far better than attention. (Note: at `BCIR-wide50m`'s `50.544M` 8-layer `d=768` GQA
3:1 geometry — `75.0%` MLP / `25.0%` attention projections — a `0.30 BPW` MLP + `8.50 BPW` Q8
attention split yields a **projected** projection-only density of `2.35 BPW`, excluding embeddings,
norms, container metadata, and alignment; this `50.544M` figure is a mathematical projection, not
yet a trained, exported, or benchmarked 50M `COMP-1` artifact.)

**Specification (Post-Training Export Extension to `BCIRQ8` & `bcir_ai_kernels.h`):**
1. **Strict width & layer admission gates:** Apply sub-1-bit compression **only** to wide linear
   projections with $d_{\text{in}}, d_{\text{out}} \ge 512$ (avoiding the $32(1/d_{\text{in}} + 1/d_{\text{out}})$
   scale floor). Because attention suffers **`12.5×` more CE damage per parameter** than SwiGLU MLP
   at `0.30 BPW` on `wide512` (`+0.1235` nats from `21.74%` body params vs `+0.0355` nats from
   `78.26%`), default policy keeps embeddings, RMSNorms, and attention/MLA projections in
   deterministic lossy `BCIRQ8` (`8.50 BPW`, gated per checkpoint against the FP32 teacher) while
   compressing SwiGLU MLPs (`W_gate, W_up, W_down` and MoE experts) to `0.30–0.55 BPW` via
   **Dual-SVID + 50-iteration Joint-ITQ + `Clipped-STE` + `Output KL (λ = 0)`** QAT (validated on
   `wide512` `6.165M`: `7.26` PPL hybrid at `2.083` effective body BPW / `2.390` total BPW vs
   `7.09` FP32, and `7.33` PPL all-layer at `0.311 BPW` with `kv_factor = 2.0`, beating published
   Eq. 11 `8.75` PPL by `-1.42` PPL at `1.54×` faster QAT). Use 1-path if ever forced onto narrow
   $d \le 256$ layers; use 2-path Residual for $d \ge 512$.
2. **Exact 1.0-bit/weight 2-nibbles-per-byte `BCIRQ8 v2` tensor encoding:** Pack 4-weight binary
   LUT nibbles for rows `[r0..r0+15]` in low nibbles and `[r0+16..r0+31]` in high nibbles of the
   same 16 bytes (verified to halve DRAM/L3 traffic and deliver `3.14×` speedup over 1-byte/nibble
   on 70B layers), protected by per-tensor CRC32 and source SHA-256 provenance matching `BCIRQ8 v1`.
3. **Deterministic `LUT4-LANES` kernel contract & provisional shape/backend-calibrated dispatch:**
   Add `LUT4-LANES` (`portable` / `AVX2` / `AVX-512` bit-identical via fixed ascending 4-weight
   group order, providing both single-token decode and 4-token weight-reusing micro-batched `mb4`
   paths plus `DECODE-THREADS` column slicing) beside `Q8-LANES` in `runtime/c/bcir_ai_kernels.h`.
   Measured Sapphire Rapids 1T **isolated linear-layer** benchmarks (`bench_lut4_packed_batched.json`)
   show `packed1b_LUT4` achieves `11.3–224.5×` decode (`N = 1`) speedup over FP16 (`11.7–130×` over
   Q8 g32), while `packed1b_LUT4_mb4` beats dense `BCIR FP32 kblock` across all tested batch sizes
   (`N = 1..256`, `2.6–8.0×` at `N = 64–256`) and crosses over against unpacked rank-matched
   `LowRank-FP32` at a **shape- and rank-dependent** batch size (`N ≈ 64–128` on `wide512`/`wide50m
   0.30b`, `N > 256` on `wide50m 0.55b`, and `N > 128` on `Llama2-7B 0.30b/0.55b`, where `mb4` stays
   `1.96–2.50×` faster). Isolated layer speedups do not transfer automatically into end-to-end
   whole-model throughput (which also includes attention, norms, embeddings, and KV cache), and any
   prefill fallback threshold $N^*(d_{\text{in}}, d_{\text{out}}, r, \text{backend}, \text{threads})$
   between packed `LUT4-LANES` and a blocked GEMM fallback is **explicitly provisional** and must be
   calibrated per shape and backend (`AVX-512` / `AVX2` / `NEON` / `portable`, 1T vs multi-thread)
   during whole-model qualification.

**Falsifiable GO/STOP Gate (Governed by Precision Policy Rules `P1–P6`):** On every exported
checkpoint (`wide10m` / `wide50m`, `d >= 512`), `COMP-1` must achieve **`>= 8×` end-to-end MLP
weight reduction** vs FP32 (`>= 3×` total artifact reduction vs `BCIRQ8`), **`>= 5×` isolated MLP
and positive whole-model single-token decode speedup** over `BCIRQ8` on AVX-512 hosts (reporting
full end-to-end decode and prefill latency separately from kernel microbenchmarks), `0` bit drift
between portable and AVX-512 `LUT4-LANES` instances, `0` unexplained nonfinite values, and pass
**both** separate Q8-attention-only and full-hybrid accuracy qualification against the frozen FP32
teacher across seeds (`<= 0.01` nat CE drift and `>= 99%` exact associative/counterfactual recall
retention for the Q8-attention sub-layer alone, failing export or falling back to FP16 attention if
exceeded; `<= 0.04` nat WikiText-2 CE drift — `<= 4.08%` PPL ratio $e^{\Delta\text{CE}}$ — and
`>= 99%` exact recall retention for the full hybrid model).

**Measured Whole-Model `50.54M` & Matched-Param `6.16M` Follow-Up ([BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md) §4):**
- Whole-model `50.54M` streaming deployment (`wide50m_fp32_120st.npz`, `Xeon 6985P-C`, `avx_diff = 0.0`,
  `q8_viol = 0.0`): `BCIRQ8_Uniform` (`49.90 MiB`, `8.25 BPW`) matches FP32 within `-0.0002` nats at
  `46.4 tok/s` (`3.15×` FP32 `14.7 tok/s`). `COMP1_Q8Attn_LBMLP_r64_res` (`14.07 MiB`, `2.28` body
  BPW) hits `164.8 tok/s` (`11.2×` FP32, `3.55×` `BCIRQ8`), while `LB_Uniform_r64_res` (`2.33 MiB`,
  `0.32` body BPW) hits `680.2 tok/s` (`46.3×` FP32). Without QAT, however, high effective spectral
  rank (`r90 = 70.8%` of `min_dim`, `stable_rank = 216.1`) causes `+0.7049` (`COMP-1`) to `+1.0415`
  (`LB_Uniform`) nats PTQ collapse — confirming that QAT is mandatory and a low storage floor does
  not imply acceptable accuracy.
- **Production BCIR Implementation & Exp 5 Baseline Checkpoint ([BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md) §7):**
  Implemented directly in `runtime/c/bcir_ai_kernels.{h,c}` (`LUT4-LANES`), `runtime/c/bcir_q8_model.{h,c}`
  / `bcir_llama.c` / `bcir_decoder_gem.c` / `bcir/frontends/models/weights_io.py` (`BCIRQ8 v2` MLP-only
  `LUT4_1B`), and `bcir/frontends/models/deploy_policy.py` (`P1–P6` qualification & `bcir.deploy_baseline.v1`),
  verified on merged `Modular-AI` PR #228 commit `8cc3f234be0bc84009b79f152ab55995ada9a499` (`wide512` KD-QAT
  `ADMITTED_HYBRID_V2` at `2.05 MiB` / `3.05×` vs `v1` / `+0.0096` nats with frozen Q8 attention and
  `bcir-qualify` GEM parity; `wide50m` zero-QAT PTQ `2.90×` smaller at `17.65 MiB` and narrow `wedge128`
  promoted to `PROMOTED_Q8_V1` with exact recall match on 6/6 circuits; `LUT4-LANES` FP32 `4.30–5.47×`
  faster than `Q8-LANES` on AVX2 with `0` bit drift).
- **Production ABI 6 `MIXER-EXT` + Beyond-the-List `Arch-7` Study ([BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md](BCIR_PRECISION_FRONTIER_AND_ARCH_STUDY_2026-11-22.md) §8):**
  Verified on `Modular-AI` merged PR #229 (`529f3f2eae601c5a39d2ffa5543e0f57795f044d` / `c707873`): `Arch-7d`
  (`3:1 GDN-2 + G1-NoPE-MLA + Canon-AC + DeepSeek mHC C=2`) leads `wide10m` (`9.51` PPL vs `Arch-2`
  `9.60` and `GQA_Full` `10.44`) with `2.04×` lower zero-QAT Dual-SVID + Joint-ITQ `COMP-1` PTQ
  error (`+0.1086` vs `+0.2214`) and `3.75 MiB` `T=4096` state; paired with `Opt_Q8_Muon_BF16Grad`
  (`7.07 B/p`), it wins the `1.024M`-token `T=256` pilot at `4.81` untouched test PPL (`-0.2949`
  nats vs `GQA_Full` `6.47`), faster wall clock than `GQA_Full`, lowest RAM (`8.76 MiB`), `4.84×`
  lower peak activations, and verified crash-atomic 0-bit-drift mid-run checkpoint resume across all 7 optimizers.
- **Verified `10M` Reference Model — `BCIR-Arch7d-10M` ([BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md](BCIR_ARCH7D_10M_PERFORMANCE_REPORT_2026-11-27.md), `Modular-AI` PR #230 `271a907`):**
  Stage 0 sizing & ablation locks in **`Arch7d_10M_B_ff928_gr32_dc128`** (`10.037M` params: `d=512, L=4 [GDN-2×3, NoPE-MLA], h=8, kvh=2, ff=928, mla_dc=128, mla_dr=32, gate_rank=32, tied=1, G1, QK-Norm, Canon-AC, mHC C=2, online_softmax=1`), clearing BCIR's `P4` width gate (`12/12` MLPs `>= 512`, `2.75 MiB` `T=4096` state = `5.82×` vs GQA, `7.79 MiB` `COMP-1` 4K footprint) whereas narrow-deep `d=384, L=8` fails `P4` (`0/24` MLPs, `17.24 MiB` 4K footprint). Across a **3-stage progressive curriculum (`T=128 → 256 → 512`, `1,114,112` real tokens)** with 0-bit-drift cross-stage `Opt_Q8_Muon_BF16Grad` (`68.2 MiB` pers., `-55.5%` vs FP32) handoff, `BCIR-Arch7d-10M` reaches **`val PPL 4.05` (`BPB 2.019`, `58.9%` acc)** and untouched test **`PPL 4.32` (`T=256`) / `4.30` (`T=512`)** (`0.0%` clip hits across Stages 2–3), extrapolates **`4×` zero-shot to `T=2048` on SHA-256-verified identical target bytes** (fixed-tail `Win64` flat `4.21` PPL with `-0.0004` nat drift vs `T=512`; fixed `16 kB` span strictly monotonic `4.43 → 4.21` PPL, `max_abs_act=2.17`, `sink=0.005`, `1.75 MiB` state), beats all 4 parameter-matched `T=256` controls and gains an isolated **`-0.1788` nats (`6.56` vs `7.84` PPL)** under equal `LR(tokens)` at `T=128`, ships a permanent `9.87 MiB` `BCIRQ8 v1` checkpoint (`+0.0001` nats vs FP32), and demonstrates **Exact Differentiable Scale-Factor `COMP-1` QAT** (`-0.2903` nats / `42.8%` PTQ gap recovery in 32 steps without STE sign-flip shock).
- Parameter-matched `6.16M` geometry (`wide_shallow_6m` `d=512, L=2` vs `narrow_deep_6m` `d=256, L=8`,
  within `0.029%` params) proves width/aspect ratio — not parameter count — controls the storage floor
  (`0.37` vs `0.47 BPW`, `2.02×` lower `r=1` floor, `1.69×` faster decode).
- On 2-thread `Xeon 6985P-C` (`768×2048, r=64 res`), `packed1b_LUT4_mb4` beats `Dense FP32` across
  `N = 1..256` (`35.9×` at `N=1`, `1.84×` at `N=256`) and crosses unpacked `LowRank-FP32` at
  `N ≈ 32` (`140.9` vs `135.2 us`), reinforcing per-host/shape/thread calibration of the prefill boundary.

### 3-Tier Hybrid Control-Surface Law: `SSP-Live × WSP × SIM` ([BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md](BCIR_WSP_SIM_HYBRID_REPORT_2026-11-27.md), `Modular-AI` PR #231 `d823c20`)

Re-auditing Takehi et al. (*Sparks of Weight-Space Programming*, Nov 2026) and Google's *Self-Improvement
Memory* (`arXiv:2611.18856`, Nov 2026) via bare-metal C11 experiments linking against unmodified ABI 6
`bcir_mixer_ext.c` (`<= 1.29e-5` stateful decode parity) establishes where State-Space Programming,
Weight-Space Programming, and `SIM` fit inside `BCIR-Arch7d`:

- **`Qwen3.5-0.8B` ↔ `BCIR-Arch7d` Structural Isomorphism:** `Qwen3.5-0.8B` is a `3:1` hybrid
  (`18× linear_attention [GDN] + 6× full_attention`, `attn_output_gate=true`, `conv k=4`), and Astra's
  winning Exp 8 edits landed strictly on deep `full_attention` layers (`L15, L19 ≡ 3 mod 4`) — directly
  isomorphic to `BCIR-Arch7d`'s `NoPE-MLA + G1` anchors (`L3` at 4L/10M; `L3, L7` at 8L/50M).
- **Tier 1 (`SSP-Live` + Decoding Harness — Recurrent `GDN-2` State `S_t`, Zero KL):** Adaptive online
  `GDN-2` state-echo damping (`S_t` damp + erase boost triggered on 4-gram echo) gains **`+10.30` pts**
  (`20.18 → 30.48`, `0` weight mutations, `0.0000` KL) on `BCIR-Arch7d-10M`, beating every single-layer
  static WSP edit; adaptive `NgramGuard` reaches **`78.93` (`loop 100% → 40.6%`, `0` KL)**.
- **Tier 2 (`WSP-1..4` — Global `NoPE-MLA` Anchors `l ≡ 3 mod 4`):** On `BCIR-Arch7d-10M`, activation
  contrast peaks at `L3` (`6.121`), where sparse `L3.wdown` (`k=64`, `0.326%` coords) gains **`+7.45`**
  (beating `L0–L2`, dense `L3`, and matched-norm random `-0.01`), and **`3` `L3.bg` `G1` scalars**
  (`0.00003%`) beat zeroing `32,430` `L3.wo` coords (`21.15` vs `20.66`, `KL=0.00031`). Parameter-matched
  uniform `GQA_Full_2M` fails WSP on **`0/4` layers (`-7.77` to `-0.55`)**, while `Canon-AC`, `mHC`, and
  static global `GDN-2` gate edits are verified traps/invariants.
- **Tier 3 (`SIM-1..3` → `bcir.sim.cig.v2` — Outer-Loop CRSI Orchestrator):** A problem-grouped `bcir.sim.v1` ledger on the
  Proposer+Selector finishes #1 (or ceiling-tied at `99+`, timed from strictly isolated cold caches)
  across **`5/5` real BCIR shifts** (`mean 98.19` vs `86.57` Transfer, `+11.62` pts; `+4.20` Cross-Dataset,
  **`+6.24` Cross-Family `GQA-2M → Arch7d-10M`** at `1.37×` faster cold wall & `9.3×` source retention,
  and **`+47.65` Cross-Precision `BCIRQ8 → established COMP-1 1b`** rescuing negative transfer at `1.28×`
  faster cold wall & `4.58×` source retention), cutting trap-locus wasted probes `2.0–2.6×` while proving
  via `n = 10` paired seeds (`p = 0.197` at `n = 6` Evolve) that production CRSI requires `>= 30–50` Evolve tasks.

### Verified 7-Upgrade Architecture & Runtime Laws ([BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md](BCIR_ARCH7D_UPGRADES_REPORT_2026-11-28.md), `Modular-AI` PR #232 `616caec`)

Auditing all 67 references in `arXiv:2611.18856`, all 42 BibTeX refs + 11 Nov 2026 follow-ups in *Sparks of Weight-Space Programming*, and `arXiv:2611.20953` established seven empirically verified architectural rules on `BCIR-Arch7d-10M` and ABI 6 (`1.24e-5` stateful parity, `0.0` episode rollback diff, `0.0` `COMP-1` parity):

1. **Production ABI 6 `AdaGC` + Kahan + Per-Group Telemetry (SHIPPED in `runtime/c/bcir_precision.{h,c}` & `bcir_mixer_ext.{h,c}`):** Per-tensor `AdaGC` EMA clipping composed *under* `grad_clip=3.0` beats global-only clipping on both `Arch7d_2M` seeds (`2.28800` vs `2.28916`) and `10M` continuation (`1.43840` vs `1.43851`) at matched throughput (`+531.5 KiB` Kahan RAM on `embed`/`norm` at `10M`, `0`-bit-drift `1T == 2T` and `BCIROPT1` v2 resume). Never drop the global `3.0` ceiling (full-batch OOD spikes regress `+0.0241` nats without it), and keep per-group `cos(g_t, m_{t-1})` diagnostic-only at small batches (`B=4` reactive OPAL throttling regresses `+0.0197` nats).
2. **Echo-Gated Output-Boundary Control (`arXiv:2512.12895`, `arXiv:2611.20953`):** Confirms uniform `final_norm_gain` alone is greedy argmax-invariant (`27.43 → 27.43`, `+0.092` dCE), whereas pairing `final_norm_gain = 0.75` + `12` sparse loop-token biases (`13` scalars) jumps `27.43 → 89.55` (`loop 90.6% → 9.4%`, `+62.12` pts) at `0` latency cost. Deploy strictly behind online echo gating (`ctrl_apply_always = 0`) to avoid `0.134` static KL on clean prose.
3. **`BCIR-FWP-Snapshot` Revisable `GDN-2` Fast-Weight State $S_t$ (`arXiv:2102.11174`, `arXiv:2610.12668`):** `GDN-2` fast-weight state $S_t$ serializes in **`0.750 MiB` FP64** (`134 us` save / `131 us` restore) or **`0.375 MiB` FP32** (`1.91e-6` max logit diff); full episode snapshot (`S_t` + `L3` MLA KV + `Canon-AC` ring + 64-bit layout-fingerprint guard) takes `1.81–2.56 MiB` (`T=64..256`, `425–601 us` restore). Rollback + rank-1 backward delta-rule erasure lifts stall recovery `27.43 → 76.56` (`loop 90.6% → 28.1%`, beating Blind Reset `30.66` and pure Rollback `72.80`) while preserving `96.97%` of $S_t$ and recovering `96.8%` of mid-episode stall prefix damage (`+0.00222` vs `+0.13692` Blind Reset).
4. **Anchored On-Policy Localized Co-Evolution (`COEV-1`, `arXiv:2605.27276`, `arXiv:2609.09134`):** Unanchored on-policy SFT collapses (`+0.125–0.223` dCE). Masking `68.75%` of non-failing tokens via `BCIR_EXT_IGNORE` + `50%` real-corpus anchoring (`OnPolicy_Localized_Anchored`) is the **only** co-evolution law clearing BCIR's `P4` `+0.04` drift gate (`+0.0213` vs `+0.0781` OffPolicy) while achieving #1 active-harness score (`71.54`, `+15.75` = `1.77×` OffPolicy's `+8.91`).
5. **Factorized Universal-Core + Turbo Overlays & `CIG` (`bcir.sim.cig.v2`):** Across 4 conflicting shifts (`Prose → Struct → ShortPrefix → COMP-1`), `Factorized_Harmony_CIG` cuts search evals `1.92×` (`25` vs `48`) and cold wall `1.75×` (`106.1` vs `185.4 s`) while eliminating forgetting completely (`98.71` mean, `0.00` forgetting vs `8.73` monolithic/`Flat_SIM_v1`); zero-label `TurboRouter` achieves `98.57` (`93.75%` route acc, `0.04` max forgetting — `213×` cut).
6. **Forward-Only `ES`/Critic vs Matched-Budget `Best-of-K` (`arXiv:2509.24372`, `arXiv:2610.08993`, `arXiv:2607.12227`):** Inside inference-only RAM (`0` backward passes), `ES` beats `MeZO`/`Random` on the `520`-param Tier-2 surface (`36.71` vs `34.63`/`31.05`, `dCE=-0.00019`) and recovers `-0.01608` nats + `+3.72` pts on `COMP-1` 12 scales; zero-edit `Best-of-4` reaches `98.98` (`0.0%` loops, `0.0` KL) at `4.37×` latency (`Best-of-8 = 99.52` at `7.91×`). The `0.18 ms` Idea-Level Critic hits tie-aware Spearman `ρ = 0.827` on held-out `D4 COMP-1`, recovering `100%` of the oracle optimum in Top-3 (`85%` C11 rollouts saved, `6.67×` faster).
7. **Muon `WeightWatcher` ESD Law, `Tracr` Circuits & `IWI5` Data-Free `COMP-1` RMS Restoration:** Muon polar orthogonalization preserves full spectral rank (`48.2` @ 2M, `92.7` @ 10M vs AdamW `-18.5%` contraction to `39.4`) and pushes ESD $\alpha$ to `5.7–7.4` (so classical SGD `[2, 4]` HT-SR bounds do NOT apply to Muon or detect `COMP-1` PPL doubling). Compiled `Tracr` parity/Dyck-1 circuits hit `100.0%` exact vs `51.2%`/`98.1%` 3-seed Adam. On `BCIR-Arch7d-10M` `IWIBench`, analytical **data-free Frobenius RMS restoration (`IWI5`, `12` scalars, `0` forward passes, `0` data) recovers `-0.11107` nats (`PPL 8.19 → 7.33`) on `COMP-1`**, while `IWI2`/`IWI3` document null/reversal boundaries of naive mid-MLP/norm projection steering.

### Verified `100M`/`200M` Scaling, `128K` Cache-Occupancy Decode & Exact Recall-Horizon Laws ([BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md](BCIR_ARCH7D_100M_200M_LONGCTX_REPORT_2026-11-28.md), `Modular-AI` PR #233 `02a5f2e`)

Extending `BCIR-Arch7d` to canonical **`100M` (`102.455M`)** and **`200M` (`208.741M`)** scales alongside a pure ISO C11 absorbed-latent streaming probe (`0`-bit `1T == 2T`, Clang 23 ASan+UBSan clean across `4/4` architectures) and controlled `6`-arm recall baselines out to `T = 65,536` (`128×`) / `131,072` (`128K` cache occupancy) establishes five architectural scaling laws:

1. **Canonical `100M` & `200M` `BCIR-Arch7d` Specifications:**
   - **`BCIR-Arch7d-100M`** (`102.455M`, `d=1024, L=12 [9× GDN-2 + 3× MLA], h=16, kvh=4, ff=1408, dc=256, gr=64`, `36/36` `P4` MLPs): `Q8_Muon` training RAM `688.3 MiB` (`7.04 B/p`, `2.27×` below FP32 AdamW), `COMP-1 = 56.2 MiB` (`6.95×`), `KV = 3,072 B/t`, `Rec = 4.50 MiB`, **`COMP-1 + 128K = 444.7 MiB`** vs `GQA_Full-100M`'s `3,112.1 MiB` (**`7.00×` smaller**).
   - **`BCIR-Arch7d-200M`** (`208.741M`, `d=1280, L=16 [12× GDN-2 + 4× MLA], h=20, kvh=4, ff=1728, dc=256, gr=64`, `48/48` `P4` MLPs): `Q8_Muon` training RAM `1,400.5 MiB` (`7.04 B/p`), `COMP-1 = 114.1 MiB` (`6.98×`), `KV = 4,096 B/t`, `Rec = 7.50 MiB`, **`COMP-1 + 128K = 633.6 MiB`** vs `GQA_Full-200M`'s `4,176.7 MiB` (**`6.59×` smaller**).
2. **Bare-Metal `100M`/`200M` Inductive Bias & `128K` Cache-Occupancy Decode Dominance:** Under matched `T=512` bare-metal training, `BCIR-Arch7d` beats `GQA_Full` by **`-0.766` nats (`PPL 18.95` vs `40.76`) & `+17.5%` faster** at `100M` (`6,144` tok) and **`-3.697` nats (`PPL 51.39` vs `2,071.5`, curing deep-GQA early logit instability) & `+20.3%` faster** at `200M` (`3,072` tok). On synthetic tiled cache-occupancy decode benchmarks (`T = 512 → 128K`, `4–6` full-scan steps after `128`-token seed), `BCIR-Arch7d` decodes **`4.52×` (`100M`: `3.24` vs `0.72 tok/s`)** and **`4.26×` (`200M`: `1.86` vs `0.44 tok/s`) faster** at `64K` with `7.8×` smaller state, and runs **`128K` cache occupancy** inside `7.8 GiB` RAM (`Arch7d-100M`: `1.65 tok/s, 388.9 MiB`; `Arch7d-200M`: `0.98 tok/s, 520.1 MiB`) while `GQA_Full` (`3,072 / 4,096 MiB` KV alone) trips the host guard.
3. **LM Extrapolation (`128×` Full-Stream to `64K`) ≠ Exact Needle Recall (`4×–8×` Zero-Shot):** Converged `BCIR-Arch7d-10M` (`T_train = 512`) holds **`PPL 4.766 → 4.784` (`+0.0037` nats)** and **exact `52.34% → 52.34%`** accuracy across 11 SHA-256-verified full-stream doublings (`T = 64 → 65,536`, `32.81 MiB` state, `0` NaN), while unscaled `NoPE-MLA` entropy grows strictly by $\Delta H = \ln 2$ per doubling (`5.609 → 10.492` vs theory `10.461`, `far_mass = 0.992`). Thus LM PPL alone hides the associative-recall cliff.
4. **Hybrid Recurrent Laziness vs Decoupled `RoPE-MLA` Symmetry Breaking (`Stage 4`, `6` Arms to `64K`):**
   - `GQA_Full_RoPE10k` (`2,048 B/t`) collapses at `2×` (`83.3% → 27.8% @ 1K → 0.0% @ 2K–4K`, `41 s/probe` `O(T²)` wall at `16K`); NTK `500k` sacrifices `T=512` (`72.2%`) for `38.9%` at `2K–4K` and `0.0%` at `16K`.
   - `Arch7d_NoPE_MLA` (`256 B/t`, `8× < GQA`) extends to `T_≥80% = 1K` / `T_≥50% = 2K (77.8%)`, but post-hoc `NoPE log_n` (`H: 5.21 → 1.50`) moves NIAH CE `< 0.001` nats because `3× GDN-2` solves `T=512` and `G1` gates down `NoPE-MLA`.
   - **Decoupled `RoPE-MLA` (`Arch7d_RoPE_MLA`, `384 B/t`, still `5.3× < GQA`)** breaks symmetry (`H = 0.12–0.29`), doubling exact retention to **`T_≥90% = 2,048 (4×, 94.4%)`** and **`T_≥50% = 4,096 (8×, 50.0%)`**, and winning 4-key `MQAR` (`33.3% @ 2K`, bounded CE out to `32K`).
   - `Arch7a_Pure_GDN2` (`0 B/t`) achieves `100% @ 2K, 83.3% @ 4K, 50% @ 8K` single-needle before recurrent overwrite (`8.3% → 0%` at `16K–64K`), while collapsing to `8.3%` on 4-key `MQAR` at `2K` — confirming why `3:1` hybrid `GDN-2 + MLA` beats both pure extremes.
   - **Promotion Rule:** Keep `NoPE-MLA` for minimal-KV LM streaming; **select Decoupled `RoPE-MLA` on `l ≡ 3 mod 4` global anchors whenever `≥90%` needle/MQAR recall is required**, paired with `T_train ≥ 8K–16K` long-context continuation for `64K–128K` recall guarantees.
5. **Depth-Scaling `IWI5` Free `COMP-1` Recovery:** Analytical data-free Frobenius RMS restoration scales superlinearly with residual depth (`-0.111` nats / `16.4%` at `4L 10M` → **`-0.1728` nats / `38.5%` at `12L 100M`** → **`-0.3211` nats / `51.4%` at `16L 200M`** with `0` forward passes and `0` calibration data).

---

## 3. Unified Architecture Qualification Ladder (`ARCH-GATE`)

Every architecture built under this roadmap must clear the **same six-stage gate** before promotion
from experimental overlay to registered BCIR model family (preventing the single-task shortcuts
caught in `gp-global` and `wedge-next`):

| Gate | Scope | Mandatory Pass Criterion |
|---|---|---|
| **G1. Numerical & ABI Law** | PyTorch AD oracle (incl. duplicate prefix & all-masked refusal), 1T vs 4T state identity, checkpoint resume, UBSan, `REMAT` parity, `run_program` parity | Max grad rel-L2 `< 1e-6`; 0 bit drift across threads/resume/REMAT; 0 UBSan findings; 0 heap allocs in step |
| **G2. Associative Binding** | `kv_single` (1-pair), `kv_curriculum` (1/2/4/8-pair), `value_swap`, `query_change` at $T \in \{128, 256, 512, 1024\}$ | `kv_single >= 99%`; 4-pair `>= 80%`; `value_swap` both-correct `>= 75%`; `query_change` both-correct `>= 75%` |
| **G3. Ordered Extrapolation** | Shared-alphabet `0..15` ordered recall trained at variable $T \in \{64,128,256\}$, evaluated at $T \in \{512, 1024, 2048, 4096\}$ + `T512` swap | `T1024 >= 98%`; `T2048 >= 90%`; `T512` swap both-correct `>= 98%` |
| **G4. Language Quality** | WikiText-2 raw bytes (and BPE where matched) at $T \in \{64, 256, 512, 1024\}$ under matched controlled buffers AND matched wall time | Match or beat `attention32` / `wide10m` CE at equal wall time; no degradation at $T=512/1024$ |
| **G5. Multi-Scale Exposure** | 10M (`wide10m`) and 50M (`wide50m`) runs with **$\ge 10\text{M}$–$50\text{M}$ training tokens** ($\ge 0.2$–$1.0$ tok/param, $\ge 3$ seeds, proper $\mu$P/LR tuning) | Separate equal-token and equal-wall-time curves; document gradient-clip saturation rate `< 5%` after warmup |
| **G6. Systems Pareto** | Native controlled buffers (`16·P + act + scratch + ws`), process peak RSS, step ms (1T/4T/8T), inference state B/layer, and time-to-quality | Report full 5-tuple; never claim a win from activation arena size alone |

---

## 4. Phased Build Sequence

1. **Phase M1 (`MIXER-EXT`, ABI 6 + Upgrade 1 `AdaGC`/Kahan/Telemetry) — IMPLEMENTED:** Landed the pluggable per-layer mixer runtime
   (`runtime/c/bcir_mixer_ext.{h,c}`, `runtime/c/bcir_precision.{h,c}`, `bcir/hosted/models/mixer_ext.py`)
   covering `GQA`, `SWA`, `Arch-1 DeltaNet`, `Arch-2 Hybrid-DN+GQA`, `Arch-4 MLA`, `Arch-7`
   (`KDA`, `GDN-2`, `G1`, `QK-Norm`, `Canon-A/C`, `DeepSeek mHC`, `TRAIN-OPT-5` `online_softmax`),
   and Upgrade 1 (`AdaGC` per-tensor EMA clipping, FP32 Kahan compensated rounding, per-tensor `cos(g_t, m_{t-1})` telemetry, per-tensor `lr_mult`, `BCIROPT1` v2 resume),
   keeping ABI 5 `bcir_decoder_train.c` untouched.
2. **Phase M2 (`BCIR-Arch7d-10M` Reference Model, `1.114M`-Token Curriculum & `4×`/`128×` Extrapolation) — COMPLETED (G1/G4/10M Reference):**
   Locked in `BCIR-Arch7d-10M` (`d=512, L=4, ff=928, mla_dc=128, gate_rank=32`, `10.037M` params) via
   Stage 0 sizing/ablation, verified progressive `T=128 → 256 → 512` curriculum (`1.114M` tokens,
   untouched test `PPL 4.30` @ `T=512`, `4×` zero-shot fixed-target `T=2048` `PPL 4.21`, `128×` SHA-256-verified full-stream `T=65,536` `PPL 4.784` with exact `52.34%` byte accuracy and `128K` tiled cache-occupancy decode at `15.9 tok/s` / `64.82 MiB`,
   permanent `9.87 MiB` `BCIRQ8 v1` checkpoint at `+0.0001` nats, merged `Modular-AI` PR #230 `8039838`;
   prior 10-arch ablation in merged PR #229 `529f3f2`; `WSP`/`SSP-Live`/`SIM` 3-tier control study in
   PR #231 `d823c20`; 7-upgrade empirical suite in PR #232 `616caec`; `100M`/`200M` + `64K–128K` recall study in PR #233 `02a5f2e`).
3. **Phase M3 (Native `Arch-7d` Inference Decode Lowering, `BCIR-FWP-Snapshot` / Echo-Gated Output-Boundary Hooks, `TRAIN-OPT-11` Remat & Tier M `10M`-Token Scaling):**
   - Lower `BCIR-Arch7d` (`GDN-2` + `NoPE-MLA` / Decoupled `RoPE-MLA` absorbed-latent streaming + `Canon-AC` + `mHC`) together with **Tier 1 echo-gated Output-Boundary Control**, **`BCIR-FWP-Snapshot` (`0.75 MiB` FP64 / `0.375 MiB` FP32 revisable fast-weight state $S_t$ + rank-1 delta erasure)**, and **`SSP-Live`** onto BCIR's `BCIRQ8 v1` /
     `BCIRQ8 v2 LUT4-LANES` inference engine (`runtime/c/bcir_q8_model.{h,c}`, `bcir_ai_kernels.{h,c}`), adding automatic **data-free Frobenius RMS restoration (`IWI5`: `-0.111` at `10M`, `-0.173` at `100M`, `-0.321` at `200M`)** before Exact Differentiable Scale-Factor `COMP-1` KD-QAT or inference-RAM `ES`.
   - Implement **`TRAIN-OPT-11` (Layer-Boundary Activation & `GDN-2` WY Rematerialization)** in `runtime/c/bcir_mixer_ext.c` to shrink `GDN-2` WY training caches (`1.44 / 2.40 GiB` at `T=4K`) and unlock `T=4K–8K` long-context continuation on `8 GiB` hosts.
   - Standardize `bcir.wsp1.weight_patch.v1` and **`bcir.sim.cig.v2`** (Factorized Universal-Core + `TurboRouter` overlays + `CIG` graph + `0.18 ms` Idea-Level Critic pre-screening + `COEV-1` anchored co-evolution) alongside `bcir/frontends/models/deploy_policy.py`.
   - Execute full Tier M (`10M` tokens, `~1.2 hrs` est. on 16-core AVX2 / `~0.43 hrs` on 32-core AVX-512)
     on `BCIR-Arch7d-10M` using the progressive `T=128 → 256 → 512` curriculum + `Opt_Q8_Muon_BF16Grad` + `AdaGC` + Kahan (`embed`/`norm`),
     and implement `Arch-5` (`BCIR-BLT` 4-byte / UAX #29 patches after UC-6).
4. **Phase M4 (`BCIR-Arch7d-50M` / `100M` / `200M` Chinchilla Scaling, Long-Context Continuation & `BCIR-MoE`):**
   - Canonical `100M` (`102.455M`, `d=1024, L=12 [9+3], dc=256`) and `200M` (`208.741M`, `d=1280, L=16 [12+4], dc=256`) bare-metal qualification (`T=256 → 512 → 1024`, `BCIROPT1` v2 `0`-bit resumes, `128K` tiled cache-occupancy decode at `444.7 / 633.6 MiB` `COMP-1 + 128K`) is verified in `Modular-AI` PR #233 (`02a5f2e`).
   - Next milestone on multi-core / BF16 GPU hardware (`~1.1 hrs` `100M` / `~4.7 hrs` `200M` Chinchilla on a single `300 TFLOP/s` GPU): run full Chinchilla pretraining with `Opt_Q8_Muon_BF16Grad` (`N ≥ 4K–16K` grad-accum + `√d`-scaled LR) + `AdaGC` + `TRAIN-OPT-11`, followed by `T_train ≥ 8K–16K` Decoupled `RoPE-MLA` continuation to guarantee `≥90%` needle/MQAR recall at `64K–128K`, and scale `BCIR-MoE` (`Arch-6`).
5. **Phase M5 (`COMP-1` Deployment Export) — IMPLEMENTED:** Landed `BCIRQ8 v2` hybrid Q8-Attention
   + Sub-1-Bit Packed-LUT4 MLP (`bcir_ai_kernels.{h,c}`, `bcir_q8_model.{h,c}`, `deploy_policy.py`)
   with permanent `bcir.deploy_baseline.v1` baseline checkpoint (`Modular-AI` PR #228 `8cc3f23`),
   verified Exact Differentiable Scale-Factor `COMP-1` QAT recovery (`PR #230` `8039838`), and zero-shot data-free Frobenius RMS restoration (`IWI5`: `-0.111` @ `10M` `PR #232` `616caec`, **`-0.1728` @ `100M` (`38.5%` cut) & `-0.3211` @ `200M` (`51.4%` cut)** `PR #233` `02a5f2e`).

---

## 5. Primary Technical References

- Yang et al., *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024): https://arxiv.org/abs/2412.06464
- Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (NeurIPS 2024): https://arxiv.org/abs/2406.06484
- Yang et al., *Gated Linear Attention Transformers with Hardware-Efficient Training* (ICML 2024): https://arxiv.org/abs/2312.06635
- Kimi Team, *Kimi Linear: An Expressive, Efficient Attention Architecture* (KDA + 3:1 NoPE-MLA, 2025): https://arxiv.org/abs/2510.26692
- Yang et al., *Gated DeltaNet-2* (NeurIPS 2026): https://arxiv.org/abs/2605.22791
- Qiu et al., *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* (NeurIPS 2025 Best Paper, G1): https://arxiv.org/abs/2505.06708
- Allen-Zhu, *Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers* (2025): https://arxiv.org/abs/2512.17351
- DeepSeek-AI, *mHC: Manifold-Constrained Hyper-Connections* (2025): https://arxiv.org/abs/2512.24880
- *8-bit Muon (`Muon-8L/AdamW-32`)* (2025): https://arxiv.org/abs/2509.23106
- *AdaGC: Adaptive Per-Parameter Gradient Clipping* (2025): https://arxiv.org/abs/2502.11034
- *Reactive Optimizers / OPAL* (2026): https://arxiv.org/abs/2610.33826
- Takehi et al., *Sparks of Weight-Space Programming* (MIT CSAIL, Nov 2026): https://rikiyat.github.io/blog/weight-space-programming/
- *Claude WSP Replication & Output-Boundary Control* (Nov 2026): https://arxiv.org/abs/2611.20953
- Pipis et al., *Output-Boundary Intervention* (2025): https://arxiv.org/abs/2512.12895
- Schlag et al., *Linear Transformers Are Secretly Fast Weight Programmers* (ICML 2021): https://arxiv.org/abs/2102.11174
- *ReHarness: Revisable Agent Harness Execution* (2026): https://arxiv.org/abs/2610.12668
- Yu et al., *Self-Improvement Memory Enables Continual Recursive Self-Improvement* (Google, Nov 2026): https://arxiv.org/abs/2611.18856
- `SIA` (`2605.27276`), Yu et al. (`2609.09134`), `ModularRSI` (`2609.14857`), `Harmony` (`2610.15150`), `Turbo` (`2609.40330`), `CIG` (`2610.05039`), Zhao (`2611.03219`), `ES at Scale` (`2509.24372`), `MeZO` (`2305.17333`), Bai (`2610.08993`), Wang (`2607.12227`), Martin & Mahoney *WeightWatcher* (Nature Comms 2021), `Tracr` (`2301.05062`), `IWIBench` (`2611.08647`)
- Qwen Team, `Qwen/Qwen3.5-0.8B` `3:1` Hybrid GDN + Full-Attention + G1 configuration: https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
- Lieber et al., *Jamba: A Hybrid Transformer-Mamba Language Model* (2024): https://arxiv.org/abs/2403.19887
- Ren et al., *Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling* (2024): https://arxiv.org/abs/2406.07522
- DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA & MoE, 2024): https://arxiv.org/abs/2405.04434
- Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens* (2024): https://arxiv.org/abs/2412.09871
- Lee et al., *LittleBit: Ultra Low-Bit Quantization via Latent Factorization* (NeurIPS 2025, v5): https://arxiv.org/abs/2506.13771
- Lee et al., *LittleBit-2: Joint Iterative Quantization for Sub-1-Bit Latent Factorization* (ICML 2026, v2): https://arxiv.org/abs/2603.00042
- Archived BCIR model-training evidence (`gp-global`, `wedge-next`, `wedge-integrated`, `wedge-query-qware`, `wedge-pr818`, `BCIR-50M-Study`): https://github.com/Mecca-Research/Modular-AI
- Pinned LittleBit / LittleBit-2 bare-metal C experiment bundle (`littlebit-sub1bit-study`, merged commit `3ec7ee5551b3740c46015b86aef9fe3e52e142bb`, PR #227): https://github.com/Mecca-Research/Modular-AI/tree/3ec7ee5551b3740c46015b86aef9fe3e52e142bb/BCIR%20Model%20Training/littlebit-sub1bit-study
- Pinned Precision Frontier & Exp 5 Deployment Baseline bundle (`precision-arch-study`, merged commit `8cc3f234be0bc84009b79f152ab55995ada9a499`, PR #228): https://github.com/Mecca-Research/Modular-AI/tree/8cc3f234be0bc84009b79f152ab55995ada9a499/BCIR%20Model%20Training/precision-arch-study
- Pinned ABI 6 `MIXER-EXT`, `Q8-Muon`, `Arch-7` & `1.024M` Pilot bundle (`mixer-ext-abi6-study`, merged commit `529f3f2eae601c5a39d2ffa5543e0f57795f044d`, PR #229): https://github.com/Mecca-Research/Modular-AI/tree/529f3f2eae601c5a39d2ffa5543e0f57795f044d/BCIR%20Model%20Training/mixer-ext-abi6-study
- Pinned `BCIR-Arch7d-10M` 6-Stage Curriculum, Controls, Fixed-Target `4×` Extrapolation & Deployment bundle (`arch7d-10m-training-study`, merged commit `803983803b72b7d313924fe5d4c3c644d969385e`, PR #230): https://github.com/Mecca-Research/Modular-AI/tree/803983803b72b7d313924fe5d4c3c644d969385e/BCIR%20Model%20Training/arch7d-10m-training-study
- Pinned `WSP` / `SSP-Live` / `SIM` Hybrid Control Study bundle (`wsp-sim-hybrid-study`, commit `d823c202c211ac4bb31c89ef35b398984a9ac4d1`, PR #231): https://github.com/Mecca-Research/Modular-AI/tree/d823c202c211ac4bb31c89ef35b398984a9ac4d1/BCIR%20Model%20Training/wsp-sim-hybrid-study
- Pinned `BCIR-Arch7d` 7-Upgrade Empirical Study bundle (`arch7d-upgrades-study`, commit `616caec3ef875c394c65266cd554893c4b21cbcb`, PR #232): https://github.com/Mecca-Research/Modular-AI/tree/616caec3ef875c394c65266cd554893c4b21cbcb/BCIR%20Model%20Training/arch7d-upgrades-study
- Pinned `BCIR-Arch7d` `100M`/`200M` Scaling, `128K` Cache-Occupancy Decode & `64K` Exact Recall-Horizon Study bundle (`arch7d-100m-200m-longctx-study`, commit `02a5f2eef5baede91be3c25e69b4091513ec9fcf`, PR #233): https://github.com/Mecca-Research/Modular-AI/tree/02a5f2eef5baede91be3c25e69b4091513ec9fcf/BCIR%20Model%20Training/arch7d-100m-200m-longctx-study
