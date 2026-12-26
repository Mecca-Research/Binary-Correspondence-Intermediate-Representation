# SLM-4 and SLM-5 · What the paired runs support

**26 December 2026. Keep four-layer GQA as the control and MPK4 as a
latency challenger.** In three matched runs MPK4 cut median 4K decode
latency by roughly half. Every seed lost next-byte quality, one lost
nearly all short copying ability and none recovered a whole passkey.
MPK8 used the smallest cache. Neither hybrid warrants promotion. Keep
BCIR's current dispatch policy.

The next decision should turn on evidence use. Run the **initial offline
RAG trial**, then UC-9 Greek with a separate generation. Revisit SLM-6
there. A replayable lookup and a reproducible projection now make that
comparison possible. They cannot ensure that a model follows a changed
fact.

[Full run archive](https://github.com/Mecca-Research/Modular-AI/tree/6a11462ce76e59e0115f7d1caa2ff5b3baf2577d/BCIR%20Model%20Training/bcir-slm45-paired-study)
· [Reproduction and metric definitions](paired/README.md)
· [Prior studies](SLM3_EVIDENCE.md)
· [Lookup and replay](../unicode/LOOKUP.md)

## One control and two hybrids

The nine recall fits pair seeds 101, 202 and 303 at 650 updates ×
16 sequences × 256 positions, or 2,662,400 inputs each. The nine
independent byte fits use 100 updates, 409,600 training positions and
32,768 test bytes per model. The latter use document-disjoint BCIR
technical text, with duplicate target windows removed. All 18 midpoint
restarts matched the next update exactly. Input order, clipping, optimizer
and learning-rate schedule match within each task. The total is
27,648,000 input tokens excluding replayed checks.

All arms have width 128, four layers, two KV groups and tied 512-way
logits. GQA4 uses four query heads throughout. MPK4 and MPK8 alternate
32-slot MPK and GQA twice with four or eight heads. In the
[#257 engine](https://github.com/Mecca-Research/Modular-AI/pull/257)
the slot mean persists between updates. Routing and noise are learned.
This isolates a head-count comparison within this engine, with feed-forward
width adjusted for the parameter budget. It does not reproduce the
learned-chain MH11 or the wider R1 models.

| Mean or fixed property | GQA4 | MPK4 | MPK8 |
|---|---:|---:|---:|
| Feed-forward width | 352 | 320 | 336 |
| Non-embedding parameters | 738,432 | 731,352 | 740,560 |
| Recall training tokens/s | 11,262 | 10,229 | 8,778 |
| Recall training peak RSS in MiB | 254.3 | 228.8 | 261.9 |
| Tokens by fastest arm's time per seed | 2,662,400 | 2,423,467 | 2,075,307 |
| Byte training tokens/s | 9,941 | 9,185 | 8,061 |
| Held-out bits per byte ↓ | 4.887 | 5.167 | 5.167 |
| Next-byte accuracy | 20.27% | 14.80% | 14.80% |

Report the seed spread because three seeds give little precision. The
byte penalty versus GQA was +0.300, +0.270, +0.270 for MPK4 and +0.301,
+0.260, +0.279 for MPK8. These are small-model document results. The
earlier BPE and larger-corpus scores use different denominators.
Equal-time numbers above describe exposure only. All quality comparisons
use the final equal-token checkpoints.

## Retrieval and sequence order

All entries are percentages. KV and MQAR use scored targets. A changed
query needs both answers correct. Updated and stale use only the two
reassigned keys in each swap example.

| Task | GQA4 | MPK4 | MPK8 |
|---|---:|---:|---:|
| KV1 at 256 | 71.00 | 70.33 | 38.67 |
| KV2 at 256 | 30.33 | 32.50 | 15.33 |
| KV4 at 256 | 13.17 | 14.42 | 7.75 |
| MQAR16 at 256 | 3.56 | 4.40 | 2.21 |
| Changed query pair at 256 | 0 | 0 | 0 |
| Updated value at 256 | 1.67 | 0.33 | 0.67 |
| Stale value at 256 | 13.17 | 16.33 | 9.50 |
| Unchanged value at 256 | 12.17 | 14.83 | 7.67 |
| KV1 at 512 | 55.83 | 51.67 | 21.67 |
| KV1 at 1,024 | 31.67 | 10.00 | 0 |
| Copy 127 symbols at 256 | 99.27 | 58.93 | 6.89 |
| Entire copy correct at 256 | 7.00 | 19.00 | 0 |
| Copy 127 symbols padded to 1,024 | 99.29 | 59.24 | 6.86 |
| Copy 511 symbols at 1,024 | 6.57 | 6.09 | 6.19 |
| Copy 2,047 symbols at 4,096 | 6.26 | 6.25 | 6.35 |
| Passkey digits at 256 | 9.60 | 10.60 | 10.53 |

The prior ordering discrepancy is reproducible within a checkpoint.
Padding after the answers leaves the useful span unchanged. Growing the
copy length tests extrapolation and all three approach random guessing
(6.25%). Both tests use teacher forcing. Only GQA4 cleared 95% symbol
accuracy at 256 on every seed. Its low whole-copy rate still matters.
MPK4's exact successes came entirely from seed 101. Its symbol scores
were 99.51%, 71.02% and 6.26%. The 4K KV and copy cases have only
four sequences per seed. Treat them as diagnostics.

No exact five-digit passkey succeeded across 1,530 evaluations of shared
prompts, including all ten insertion bins. The
[exposure audit](paired/exposure.py) found that copying received 62.70%
of the mean step-normalized loss weight, passkeys 2.93%, swaps 2.25%
and changed queries 0.30%. These weights precede optimization. Test
task-balanced loss against the current mixture at fixed exposure before
attributing the failure solely to architecture.

## Cache and real batch-one serving

Two prompts per length and seed, all prompt steps, then 32 greedy steps
per prompt. Means of within-seed latency statistics are shown below.
The 4K payload counts FP16 keys and values and any FP32 slot vectors and
FP64 beliefs. For T positions, G groups, H heads, head width D, S slots
and w bytes per KV element, a GQA layer needs 2wTGD bytes and an MPK
layer needs HS(4D + 8). The timed allocation leaves another 32 positions
for continuation. Workspace, weights and process RSS are separate.

| Metric | GQA4 | MPK4 | MPK8 |
|---|---:|---:|---:|
| FP16 4K payload in KiB | 4,096 | 2,082 | 1,060 |
| FP16 256 p50 in µs | 131 | 102 | 129 |
| FP16 4K prefill in ms | 3,239 | 1,728 | 2,330 |
| FP16 4K p50 in µs | 1,239 | 623 | 884 |
| FP16 4K p95 in µs | 2,045 | 1,339 | 1,792 |
| FP16 4K continuation tokens/s | 728 | 1,391 | 986 |
| FP32 4K p50 in µs | 1,315 | 645 | 913 |
| FP32 / FP16 top-1 changes across prompt positions | 0 / 1 | 1 / 2 | 0 / 0 |

Compare each cached prompt position to a full causal pass across
256, 512, 1,024 and 4,096 (35,328 positions per arm and precision).
Largest absolute FP16 logit differences were 0.00173, 0.00191 and
0.01080 respectively. Even FP32 changed one MPK4 top choice at 4K.
Cache parity remains open. Cache timings use stock GEMV. The following
experiment affects only dense forwards.

## Can a mathematical cost model choose macro-assembly?

[The selector](paired/selector.py) fits per-kernel log latency from
matrix work, data movement, transpose flags, packing and 6 × 16 tile
occupancy. It trains on 168 shapes and predicts 87 disjoint shapes
with a 5% margin for changing the stock choice. The paired benchmark
requires identical FP32 output bytes on every call pair. The available
tensor mask was 7 (including AVX-512) and the assembly mask was 3.
The comparison allows BCIR's tensor path to use host vectorization.

| Held-out metric | Stock | Model |
|---|---:|---:|
| Faster choice by median | 33/87 | 68/87 |
| Sum of one median per shape | 28.770 ms | 28.032 ms |
| Extra time over best measured choice per shape | 8.02% | 5.25% |

41 votes changed. Median absolute percentage error was 6.69% on the
tensor path and 5.11% on assembly. Aggregate time fell 2.56%. These
shape figures give one call to each geometry. The model workloads
weight them differently.

| Mean of warm dense forward medians in ms, stock → chosen | GQA4 | MPK4 | MPK8 |
|---|---:|---:|---:|
| 256 | 14.86 → 13.38 | 12.61 → 12.27 | 15.94 → 16.00 |
| 1,024 | 118.31 → 131.00 | 83.06 → 88.00 | 141.59 → 128.91 |
| 4,096, all fallback | 1,623 → 1,662 | 876 → 880 | 1,549 → 1,552 |

[Link-time instrumentation](paired/evaluate.inc) counts each table
hit and fallback. All dense logits matched byte for byte. At 1,024,
16 calls changed per forward in each architecture. For GQA4 the model
predicted 18.72 → 18.34 ms for covered operations, yet the total pass
regressed. The 4K control shows timing variation even without changed
calls. Keep this policy experimental. A future compiler trial should
calibrate by host, thread count, call frequency and cache reuse, hold
out entire workloads and require repeated whole-model wins. No runtime
dispatch, #863 Q8 path, driver or HAM change is proposed here.

## SLM-4 and SLM-5 handoff

The [envelope](../unicode/envelope.py) records the trusted request,
decision and result on the existing BCIR-Unicode arc. Its input address
excludes decisions. Replay re-derives authorization and every candidate,
then checks scans, modeled cost and ranked output. SLM-5 projects an
already pooled hidden state through a generation-bound BCIRQ8 matrix to
a Q15 request. Lookup stays outside the decoder.

The [distillation experiment](distill_projection.py) uses CPU PyTorch
2.8.0, seed 101, a frozen, randomly initialized one-layer, width-32
HostedLlama and four categories (Lu, Ll, Nd, Po). It fits 24 ASCII
characters for 80 steps and orients the Gram solution with a train-only
orthogonal fit. Gram loss fell from 0.44394 to 0.03308 against the
orthogonal reference 0.20833. After alignment, category argmax was
24/24 train and 2/8 held out. Searching all 2,285 UC-8b rows yielded
24/24 and **1/8**. Out-of-class rows share a negative prototype and
sometimes win. Native Q15 and independent scalar projection agreed on
32/32 inputs. Exhaustive rankings and DER replay agreed throughout.
A second fit reproduced the artifact and query witness byte for byte.
This fixture establishes reproducibility. A useful multilingual head
still needs a trained backbone, harder negatives and unseen-script tests.

```bash
python3 training/tools/slm/distill_projection.py "$work/l2"
cmp "$work/l2/projection.json" training/tools/slm/fixtures/categories.q8.json
cmp "$work/l2/witness.json" training/tools/slm/fixtures/categories-query.json
python3 training/tools/unicode/verify_unicode.py --group envelope
python3 training/tools/unicode/verify_unicode.py --group projection
```

## Decision checkpoint

1. Freeze weights and UC-8b. Use the same subjects and relations across
   old, changed, revoked and missing evidence. Compare no retrieval,
   exact, shuffled, wrong subject, wrong relation and verified retrieval.
   Score citation spans, unauthorized releases, abstention, raw switches,
   verifier corrections, full latency and memory separately. Require zero
   unauthorized releases. Retain the proposed 12/16 raw Fact16 switch
   criterion from the [training review](SLM3_EVIDENCE.md).
2. Add Greek in a distinct UC-9 generation. Reissue head and corpus pins.
   Repeat Latin controls alongside script-specific joins, normalization,
   segmentation, confusables and retrieval. If failures begin before
   ranking, repair the database or repertoire first.
3. Reassess SLM-6 after that comparison. If retrieval is sound and answers
   still ignore evidence, test bounded verification callbacks with a
   deliberately invalid higher-scoring proposal. Keep 50M training and
   stable decoder promotion behind SLM-12/13. The
   [joint tracker](../../../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#database-delivery-tracker)
   holds the single next build.

## Run environment

The cloud host reported AMD EPYC 9V74 80-Core Processor, family 25,
model 17, stepping 1, microcode 0x1000065, 2596.142 MHz and 1,024 KB
cache via /proc/cpuinfo. The process had nine logical CPUs (0–8) and
10,206,448 KiB visible RAM. Linux 6.18.64, GCC 14.2.0, Python 3.12.16,
NumPy 2.3.5, CPU PyTorch 2.8.0 and safetensors 0.8.0. C builds used
`-O3 -std=c11 -march=x86-64-v3 -ffp-contract=off`. Training used two
workers, evaluation one. Timings describe a shared host. The archive's
`inputs.json` contains raw feature flags and file pins. SHA-256 of
`SHA256SUMS` is
`647bd5d33d1c728bb94433e2a3e15201a24b2cb9da2a57630e63962955d61c96`.
