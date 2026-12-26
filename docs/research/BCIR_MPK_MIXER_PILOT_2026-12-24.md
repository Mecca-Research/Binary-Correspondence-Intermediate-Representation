# MPK: a Markov / path-integral / Kalman slot mixer, and its R0 pilot

24 December 2026. Experimental. A separate test arm beside the bake-off's proven attention layers (B0,
A2); it changes no earlier result. Engine: MIXER-EXT (ABI 6, then 7 with `mpk_states`; 8 since the size
ladder appended `wedge_rank`) on the AMX
policy (FP64 guard off), the same build that ran R0 and R0b, extended by one mixer kind.

## Why this experiment

R0 and R0b on this engine left two facts in place:

1. Plain GQA recalls. B0 (GQA x 4) and A2 (GQA x 2, wider MLP) are the recall controls.
2. Delta-rule layers next to attention do not. Every GDN-2/GQA hybrid at 3:1, 2:1 and 1:1, gated or not,
   sits at 0.6 to 7.5% kv1 against B0's 51.7%, so a cheaper recurrent state has so far cost recall.

The question here: can a recurrent layer built from three classical ideas (a Markov chain over latent
states, the path-integral sum over that chain's paths, and a Kalman filter per state) sit beside the
proven attention layers and keep, or add to, their recall at a fixed decode state?

## The mixer (BCIR_MIXER_MPK = 6)

Each head h keeps S latent states (S = 16 unless named). For each state j it keeps a Kalman mean
M(j) in R^dh and a variance P(j), and the head keeps a belief alpha over the states. Per token t, from
the layer's normalized input x_t: q_t, k_t, v_t (dh per head, three d x d projections) and one
observation-noise pre-activation per head (w_r x_t + b_r).

| Part | Equation | Role |
|---|---|---|
| Markov chain | A = row-softmax(Theta_h); pi_t = A^T alpha_{t-1}, alpha_0 uniform | learned transition kernel; Chapman-Kolmogorov prediction |
| Path integral | phi_t(j) = k_t . u_j / sqrt(dh); alpha_t = pi_t (.) exp(phi_t) / Z_t | forward algorithm: alpha_t(j) is the normalized sum over every state path ending in j of exp(-S[path]), with action S = -sum log A - sum phi (a discrete Euclidean path integral) |
| Kalman predict | Pb(j) = P_{t-1}(j) + Q, Q = softplus(q_h) | each slot is a random walk with process noise Q |
| Kalman gain | R_t = softplus(w_r x_t + b_r) + 1e-4; K_j = alpha_t(j) Pb / (alpha_t(j) Pb + R_t) | the belief scales slot j's observation precision; R_t lets a token decline to write |
| Kalman update | M_t(j) = M_{t-1}(j) + K_j (v_t - M_{t-1}(j)); P_t(j) = (1 - K_j) Pb | an uncertainty-gated delta rule: an empty slot (large P) takes the value, a confident slot resists |
| Read | y_t = sum_j softmax_j(q_t . u_j / sqrt(dh)) M_t(j), then per-head RMSNorm and W_o | content-addressed read over the slot means |

P_0 = softplus(p0_h). Theta starts as a sticky chain (diagonal logit 3, so each state keeps 57% of its
mass at S = 16); Q starts at softplus(-4) = 0.018 and P_0 at 1.

Three properties were designed in for recall:

- **The chain can bind neighbours.** At a key the emission picks a state; one step later the prior pi
  still points there, so the following value token can be written into the key's slot without any
  convolution or attention below it. (The chain ablation below shows this matters only when MPK is
  alone; beside attention the model finds the binding without it.)
- **The Kalman gain filters writes.** A filler token can learn a large R and leave every slot as it was;
  an empty slot (P near P_0) takes a new value at once.
- **The state is fixed.** Decode keeps H x S x (dh + 2) values per layer (8.5 KiB FP32 at S = 16), at any
  context length.

How it maps onto the UTC primitive-calculus framing (my reading, not a claim of the theory): the
transition kernel is a discrete master equation over S states, the sticky diagonal is a persistence
attractor, and the Kalman variance is an explicit per-state uncertainty layer that the gain reads.

### Implementation

- `runtime/c/bcir_mixer_ext.c`: one task per (batch, head) on the engine's pool, FP64 throughout. The
  forward stores alpha, pi and P per step and the slot means at each chunk start (`delta_chunk`); the
  backward replays one chunk of means at a time and runs the exact reverse-mode recursion (read
  softmax, Kalman update, normalization, transition). Parameter gradients go to per-task buffers and
  are reduced on the caller in task order, so 1 thread and N threads give the same bits.
- New spec field `mpk_states` (0 = 16, at most 256), appended to `bcir_ext_spec` and to the Python
  binding. Appending it changes the struct's size, so the library's ABI version moves from 6 to 7 and
  the binding refuses any other version (a caller built against ABI 6 would pass a shorter spec).
  The size ladder's `wedge_rank`, appended after it, moved the version on to 8 for the same reason.
  New tensors per MPK layer: `mpk_wr`, `mpk_br`, `mpk_trans`, `mpk_u`, `mpk_qn`, `mpk_p0`,
  plus the usual `wq`, `wk`, `wv`, `o_norm`, `wo`. The G1 gate, Canon and mHC options apply as for
  every mixer.
- `mem.infer_rec_state_bytes` counts H x S x (dh + 2) doubles per MPK layer.

### Tests

- `test_mixer_ext.c`: finite-difference AD on MPK alone (S 6, a short last chunk) and on a 1:1 MPK/GQA
  hybrid with the G1 head-wise gate; a dense finite-difference sweep of every MPK-specific parameter;
  1 thread vs 3 threads bit identity over 3 AdamW steps; the recurrent-state byte count. Every existing
  check still passes.
- `bcir/tests/test_mixer_ext.py`: an MPK/GQA model trains, loss falls, 1 and 3 threads match, the state
  bytes are as stated, and `mpk_states` above 256 is refused.
- Regression: B0 and A2 on seed 101 reproduce their 2026-12-20 and 2026-12-23 records bit for bit on
  this build (B0 loss 1.64351, kv1 57.8%; A2 loss 1.63801, kv1 58.4%), and B0 seed 202 is re-run in the
  seed queue for the same check.

## The pilot

R0 as in R0b: about 0.74M non-embedding parameters (d 128, 4 heads / 2 KV heads, vocabulary 512), one
pass over the frozen 5M-token stream `r0_train_T256_s<seed>.rcl`, every `recall/eval/` set up to
T = 1,024 scored with the weights fixed; batch 16, AdamW, weight decay 0.02, cosine schedule. Each arm's
MLP width is matched to B0's non-embedding count within 2% (`r0_run.py`'s `matched_ff`).

| Arm | Layers |
|---|---|
| B0, A2 | references, re-run on this host and build |
| M4 | MPK x 4 |
| M4s32 | MPK x 4, 32 states |
| MH11 | (MPK, GQA) x 2: the H2nr11 layout with MPK in GDN-2's place |
| MH11a | (GQA, MPK) x 2: attention first |

Seed 101 first at peak learning rate 5e-4 (R0b's rate), plus 1e-3 for M4 and MH11; then seeds 202 and
303 for the arms that pass. Both R0b rules are applied against B0: the 2026-12-22 keep rule (kv1 and
MQAR-16 within 5 points of B0) and the R0b gate (kv1 at least 0.9x B0's, MQAR-16 within 5 points).

## Results

Raw records, logs, queue scripts and the aggregate: project files,
`modular-ai/markov-pi-kalman-2026-12-24/` (`pilot/lr5e-4`, `pilot/lr1e-3`, `pilot/chain-uniform`,
`refs/`, `mpk_results.md`, `mpk_summary.json`). B0 and A2 seeds 202 and 303 are the 2026-12-20 and
2026-12-23 records, which this build reproduces (see Tests).

### Three seeds at 5e-4 (accuracy %, T = 256 unless named)

| Arm | seeds | final loss | kv1 | kv2 | kv4 | MQAR-16 | value swap | query change | ordered | passkey | kv1 T1024 | keep (12-22) | R0b gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| B0 | 101,202,303 | 1.764 ± 0.106 | 51.7 ± 5.9 | 30.5 ± 2.3 | 17.4 ± 1.4 | 5.2 ± 0.1 | 10.5 ± 0.7 | 17.0 ± 0.6 | 100.0 | 27.3 ± 2.7 | 35.3 ± 12.7 | ref | ref |
| A2 | 101,202,303 | 1.745 ± 0.093 | 63.8 ± 4.9 | 36.4 ± 2.3 | 19.2 ± 1.0 | 5.4 ± 0.1 | 10.5 ± 1.0 | 18.9 ± 0.9 | 100.0 | 26.7 ± 1.6 | 22.9 ± 11.4 | keep | pass |
| **MH11** | 101,202,303 | **1.708 ± 0.112** | **72.0 ± 2.5** | 40.9 ± 1.2 | 21.9 ± 0.8 | 5.6 ± 0.1 | 12.5 ± 0.5 | 20.1 ± 0.3 | 100.0 | **49.0 ± 4.5** | 32.2 ± 20.8 | keep | pass |
| M4 | 101,202,303 | 3.432 ± 0.044 | 77.7 ± 2.4 | 42.8 ± 1.1 | 22.4 ± 0.7 | 5.1 ± 0.3 | 10.8 ± 0.6 | 20.7 ± 0.6 | **9.6 ± 0.2** | 41.4 ± 3.6 | 61.4 ± 7.7 | keep | pass |

Paired by seed, MH11 beats both references on kv1 and on final loss on every seed:

| seed | kv1 B0 / A2 / MH11 | final loss B0 / A2 / MH11 |
|---|---|---|
| 101 | 57.8 / 58.4 / 74.9 | 1.644 / 1.638 / 1.580 |
| 202 | 46.1 / 67.8 / 71.1 | 1.841 / 1.808 / 1.781 |
| 303 | 51.3 / 65.2 / 70.1 | 1.808 / 1.790 / 1.764 |

### Seed 101 only

| Arm | lr | final loss | kv1 | ordered | passkey | kv1 T1024 | note |
|---|---|---:|---:|---:|---:|---:|---|
| M4s32 | 5e-4 | 3.340 | 83.1 | 10.3 | 45.0 | 75.8 | 32 states: more recall, still no ordered copy |
| MH11a | 5e-4 | 1.648 | 50.2 | 100.0 | 29.3 | 42.0 | attention first: no gain over B0 |
| M4 | 1e-3 | 3.576 | 1.0 | 6.3 | 17.0 | 1.2 | collapses |
| MH11 | 1e-3 | 1.658 | 28.4 | 100.0 | 42.3 | 10.5 | recall halves |

### Is the Markov chain doing the work?

The learned transition logits barely move: after training, every head's average stay probability is
0.57, its starting value, and Q and P_0 stay within a few percent of theirs. So the chain was frozen at
uniform 1/S (`--mpk-chain uniform`, logits 0, learning rate x 1e-9), which turns the path sum into a plain
softmax over states.

| Arm | seed | kv1 learned / uniform | final loss learned / uniform | passkey learned / uniform |
|---|---|---|---|---|
| MH11 | 101 | 74.9 / 78.2 | 1.580 / 1.581 | 52.5 / 49.9 |
| MH11 | 202 | 71.1 / 69.9 | 1.781 / 1.785 | 50.6 / 48.3 |
| MH11 | 303 | 70.1 / 69.3 | 1.764 / 1.763 | 44.0 / 44.2 |
| MH11 | mean | 72.0 / 72.5 | 1.708 / 1.710 | 49.0 / 47.5 |
| M4 | 101 | 76.0 / 67.0 | 3.381 / 3.415 | 37.6 / 26.5 |

In the hybrid the chain makes no difference: the gain comes from the Kalman-gated, content-addressed
slots. In pure MPK, where nothing else links neighbouring tokens, the chain is worth about 9 points of
kv1 on one seed.

### Speed and state

Training tok/s measured on each arm's seed-101 run, alone in this container on 4 threads (the R1-lite
and memory tasks ran in their own containers; load stayed at this run's own 3 to 3.6):

| Arm | tok/s | 4K decode state, FP32 |
|---|---:|---:|
| B0 | 84,912 | 8,192 KiB |
| A2 | 117,486 | 4,096 KiB |
| MH11 | 45,344 | 4,113 KiB (2 GQA layers + 17 KiB) |
| MH11a | 49,523 | 4,113 KiB |
| M4 | 32,492 | 34 KiB |
| M4s32 | 19,106 | 68 KiB |

The MPK core is scalar FP64 and runs one (batch, head) task per thread step; it has had no speed work.
For scale, the GDN-2 1:1 hybrid ran at 48% of B0's speed in R0b and MH11 runs at 53% here.

## What it means

1. **A recurrent layer can now sit beside the proven attention and add recall.** MH11 keeps A2's two
   GQA layers, adds two MPK layers in GDN-2's place, and lifts kv1 from 63.8% (A2) and 51.7% (B0) to
   72.0%, passkey from about 27% to 49%, with slightly lower loss on all three seeds. The GDN-2 layers in
   the same layout pulled recall down to 7.3%.
2. **Order matters.** MPK has to read the raw token stream: with attention first (MH11a) the gain is gone.
3. **Fixed state recalls, but cannot copy.** Pure MPK has the best kv1 (77.7%, 83.1% at 32 states) and
   the best long-context kv1 (61.4% at T1024, B0 35.3%) in 34 KiB of state, but fails the 127-symbol
   ordered copy, which needs more than 16 slots per head. Attention layers cover that.
4. **The physics framing is half earned.** The Kalman part (uncertainty-gated writes into slots) does the
   work. The Markov chain and the path sum over it add nothing beside attention and help only when MPK
   is alone. A static chain gets little gradient; a token-conditioned transition is the obvious next
   variant before dropping it.
5. **Open limits.** MQAR-16 and MQAR-32 sit at chance for every arm, B0 included, so multi-query recall
   is untested at this size. One learning rate (5e-4) was tried with 3 seeds; 1e-3 hurts MPK badly.

## Recommendation

A full run is worth it for MH11, with the uniform-chain variant beside it, as two extra arms in R1-lite
(4.4M parameters, no-Wikipedia mix, B0 and A2 as controls, LR 0.5x / 1x first since 2x already hurts at
R0), then 3 seeds for whichever keeps its lead on language-model loss. Pure MPK is not a language-model
candidate because of the copy failure. Before R2, the MPK core needs a vectorized FP32 forward and a
token-conditioned transition variant; both are engine work, not new training.
