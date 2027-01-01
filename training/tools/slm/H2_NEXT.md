# H2 training decisions after the two UC-8b studies

**H2-A1 and H2-A2 are complete.** See the [measured results and
reproduction steps](H2_RESULTS.md). Neither 12-layer control reached
the recall gate. Keep four-layer GQA as a reference and test clipping
and warmup before another mixer sweep. The [fresh staged study](H2_STAGED.md)
keeps the same control. [SLM-2 through SLM-5](../unicode/LOOKUP.md)
cover the hosted path. The [paired test](SLM45_RESULTS.md) follows the
[training review](SLM3_EVIDENCE.md). The [UC-9 replay](UC9_RESULTS.md) measured
offline changes with fixed weights. The [Cyrillic replay](UC9_CYRILLIC.md)
adds mixed-script controls. [Armenian and Georgian](UC9_ARMENIAN_GEORGIAN.md)
extend the comparison. [Hebrew and Arabic](UC9_HEBREW_ARABIC.md) add
two more. [Syriac](UC9_SYRIAC.md) adds an eighth. [Thaana](UC9_THAANA.md)
adds a ninth, [NKo](UC9_NKO.md) a tenth, [Devanagari](UC9_DEVANAGARI.md)
an eleventh, [Bengali](UC9_BENGALI.md) a twelfth, [Gurmukhi](UC9_GURMUKHI.md)
a thirteenth, [Gujarati](UC9_GUJARATI.md) a fourteenth, [Odia](UC9_ODIA.md)
a fifteenth, [Tamil](UC9_TAMIL.md) a sixteenth and [Telugu](UC9_TELUGU.md)
a seventeenth. [Kannada](UC9_KANNADA.md) adds an eighteenth.
[Malayalam and AIS-1](UC9_MALAYALAM.md) add a nineteenth.
[Sinhala and AIS-2](UC9_SINHALA.md) add a twentieth.
[Thai and AIS-3](UC9_THAI.md) add a twenty-first. Keep the reader,
the four-way lexical ties and the district relation controls for Lao.
Check each join against nested loops before comparing speed. Include
absent and duplicate keys, mixed types and stale generations. Replay
the solo, batched and cached decisions under fresh authority.
The [Armenian reader diagnostic](UC9_ARMENIAN_GEORGIAN.md#why-the-reader-abstained)
isolated two abstentions on one place name. In the next reader study,
vary overlap between subject and relation independently of relevance.
Use fresh positive, reversed and near-match pairs and report reader
abstention separately from the exact selector. Keep the current cutoff
and learned inputs fixed for repertoire comparisons.

## H2-A0 · recall and decoder state

We rebuilt the [six-arm engine](https://github.com/Mecca-Research/Modular-AI/tree/7eb944250eb344d4aa719adbce5783c6d4c08fef/BCIR%20Model%20Training/bcir-uc8b-slm-vs-opt-study/src)
at `7eb94425` against BCIR's CPU units. Only the GDN-2 to NoPE-MLA
schedule changes in the engine. [The driver](h2_recall.inc) calls its R0
generator, forward/backward path, AdamW and decoder allocator. This test
isolates backbone behavior. No character features, text tokenization,
retrieval, auxiliary supervision or transfer probe runs during training.

The reference pair uses the four-layer, width-128 shapes from
[the original R0 runs](https://github.com/Mecca-Research/Modular-AI/tree/7eb944250eb344d4aa719adbce5783c6d4c08fef/BCIR%20Model%20Training/bcir-uc8b-slm-vs-opt-study/results/stage1_r0_runs.jsonl).
The ratio sweep uses 12 layers, the smallest depth divisible by 4, 3 and 2.
Width 64 keeps capacity near the reference. Compare ratios **within** this
second group. Crossing groups also changes width, depth and feed-forward
capacity.

| Shape | Mixer | Parameters | Mean recall ± seed SD | 4K state ratio | Constant-answer seeds |
|---|---|---:|---:|---:|---:|
| 4 × 128 | GQA (B1) | 763,264 | 61.76% ± 0.57 | 1.00× | 0/3 |
| 4 × 128 | 3:1 (H1) | 751,488 | 6.23% ± 0.48 | 7.39× | 3/3 |
| 12 × 64 | GQA (B1) | 731,456 | 23.09% ± 13.66 | 1.00× | 1/3 |
| 12 × 64 | 3:1 | 742,076 | 6.75% ± 0.68 | 7.46× | 3/3 |
| 12 × 64 | 2:1 | 739,576 | 6.75% ± 0.68 | 5.72× | 3/3 |
| 12 × 64 | 1:1 | 734,576 | 7.55% ± 1.19 | 3.90× | 1/3 |

Each seed scores 96 episodes per task, 672 answer positions altogether.
The score equally weights single-key, four-pair, value replacement and
eight-pair multi-query recall. Uniform guessing among the 16 possible
values gives 6.25%. A constant-answer seed emits one ID across all 672
positions. Even four-layer B1 scored only 18.23% on the multi-query task.
Report every task alongside the mean.

The state ratio divides same-shape B1 bytes by candidate bytes at a
4,096-position capacity. Count FP32 keys and values or compressed latents,
recurrent matrices, convolution rings and the shared 36 KiB of token,
clause and anchor history. Exclude parameters, workspace and allocator
overhead. The mixer-only counter gives 5.80× for 2:1. **This is allocation
accounting.** Training and recall used 48 positions. Neither long-context
accuracy nor 4K latency follows from these ratios.

No candidate met both 50% mean recall and at least 4× smaller state.
The target range of 4–5× sets a floor of 4×. Compression above 5× is welcome.
The weak 12-layer GQA result prevents attributing failure solely to the
mixer. The [run archive](https://github.com/Mecca-Research/Modular-AI/pull/244)
contains queries, scores, per-step logs, state counts and model weights.

## H2-A1 · run the control grid

Use a Linux x86-64 AVX2/FMA/F16C host with GCC, Python 3.12 and NumPy.
Set `PEER` to the original `7eb94425` revision of the `bcir-uc8b-slm-vs-opt-study` directory from
[Modular-AI #243](https://github.com/Mecca-Research/Modular-AI/pull/243).
The runner checks four source digests and builds in a temporary directory.
Use a fresh output directory for each run. The plan command only prints jobs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 training/tools/slm/h2_recall.py --stage calibration --plan
python3 training/tools/slm/h2_recall.py --stage calibration \
  --peer "$PEER" --out build/h2-a1
python3 training/tools/slm/h2_recall.py --stage calibration --out build/h2-a1
```

To reproduce H2-A0 use `--stage ratio` with a different output directory.
The final command without `--peer` verifies and re-scores a saved run.

1. Run all 24 jobs. Cross depths 4 and 12 with widths 64 and 128 for GQA
   and 3:1 H1 on seeds 101, 202 and 303. Compare the new 4 × 64 and
   12 × 128 groups with the replayed controls. Head width stays 32, with
   one KV head per two queries. The H1 feed-forward widths are 208 and 256
   respectively at model widths 64 and 128. B1 uses the engine's parameter
   match. Parameter counts vary across shapes. Treat this as a diagnostic.
2. Preserve the original 260 updates, batch 8 × 48, 27-step warmup,
   peak LR 0.003, cosine decay, decay weight 0.01, clip 1, F16C block
   moments and two workers. Require identical training and evaluation
   episode digests across arms per seed. Check finite gradients, per-task
   recall, distinct predictions and the 4K allocation independently.
3. Require the original positive control to reproduce within reported
   precision on the same host. For a 12-layer shape to support another
   ratio trial, its B1 mean must reach 50% and no B1 seed may collapse.
   If it fails, inspect query positions, supervised masks, logit diversity,
   gradient clipping and loss by task. Test a longer budget and LR in
   separate development ablations before changing the mixer again.
4. If a shape passes, repeat 3:1, 2:1 and 1:1 at that shape with identical
   training examples. Retain the recall and state floors and require
   multiple predicted IDs per seed. Recheck any selected point on fresh
   held-out episodes before scaling. These exploratory thresholds cannot
   authorize stable runtime promotion.

## Original Unicode comparison before the peer revisions

[BCIR #852](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/852) reports
[Modular-AI #243](https://github.com/Mecca-Research/Modular-AI/tree/7eb944250eb344d4aa719adbce5783c6d4c08fef/BCIR%20Model%20Training/bcir-uc8b-slm-vs-opt-study). [BCIR #853](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/853)
contains the [fixed-input B1 experiment](README.md) recorded in #244.
The [independent reanalysis](https://github.com/Mecca-Research/Modular-AI/blob/6b07962ca3a506c38252ee43e1a5a8ea0fe2ff17/BCIR%20Model%20Training/bcir-uc8b-b1-slm1-study/CROSS_STUDY.md) verifies all 30 peer files and 42
R0/R1/R2 records. Real UC rows yielded lower bits per byte than shuffled
rows on each paired seed. The mean change was −0.01935 for fixed B1,
−0.04826 on #243 R1 general text and −0.07946 on its technical text.
The two experiments differ in corpus, intervention, optimizer, host and
timing. Pooling their scores would obscure those differences.

In #853 the primary accuracy interval includes zero and non-ASCII top-five
hits were zero in both samples. In #243 R1 the hybrid averaged 4,596
estimated training bytes/s, with 3.16 MiB mixer state versus SLM-UC's
24.00 MiB. The no-feature v2 control led median short F16C decode at
1,438.99 tokens/s, ahead of SLM-UC at 1,425.08. At R2 only seed 101
ran 4× extrapolation. Its 2.78818 BPB for the hybrid versus 2.79608 for
SLM-UC is a one-seed result. The zero fields for seed 202 represent skips.

## A2 controls from the initial review

The table records the six original findings at the initial revisions.
The [A2 report](H2_RESULTS.md) covers the revised engine, fresh control
runs and remaining limitations. The [later checkpoint review](https://github.com/Mecca-Research/Modular-AI/pull/243)
also motivates verifying the fitted model digest before final scoring.

| Finding | Required correction and test |
|---|---|
| [Transfer topology](https://github.com/Mecca-Research/Modular-AI/pull/243#discussion_r4993317038) | The separate two-layer transfer model drops MLA from a 3:1 cycle. The four-layer recall probe keeps it. Log realized mixer lists for both. Repeat transfer with complete cycles before attributing it to H1. |
| [Cache identity](https://github.com/Mecca-Research/Modular-AI/pull/243#discussion_r4993317044) | Hash actual train, development and test shards, both LUTs, tokenizer, generation, binary, schedule and checkpoint before reuse. Mutate just one validation shard or LUT and require a cache miss for sweeps, fits and decode. |
| [Normalization](https://github.com/Mecca-Research/Modular-AI/pull/243#discussion_r4993317048) | Stream complete normalization segments across chunks. Compare 30,000 repetitions of 漢, split combining runs and CRLF to one-shot NFC+LF. Never emit a torn scalar. |
| [Partial BPE](https://github.com/Mecca-Research/Modular-AI/pull/243#discussion_r4993317056) | The frozen tokenizer has 34 partial merges. IDs 721 and 141 spell `E2 88` and `89` for ∉. Keep pending bytes until completion. Compare full and cached resolution at every split, with no future byte access. |
| [Tokenizer control](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/852#discussion_r4993389885) | Raw B1 used LR 0.002 and v2 no-feature 0.0035. Repeat both at the same LR, then allow equal development tuning separately. Match exact scored bytes and report any corpus-average estimates separately. |
| [Feature control](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/852#discussion_r4993389889) | The shuffled path also disables live fallback and changes auxiliary labels. Use the same resolver and true labels on both sides. Permute only completed input rows. Cross this with auxiliary loss on/off. |

## H2-A2 · original staged pre-alignment protocol

Use the [SLM-7 contract](../../SLM_ROADMAP.md#slm-7--tabular-pre-alignment-feature-embeddings-the-router-the-stage)
after SLM-1. Freeze a per-script development and locked test split before
building pairs. Train `FeatureEmbedding` and the auxiliary head on training
rows only. Pair UTS #39 skeleton matches and UCA level-1 matches separately
with negatives for each relation. Sweep the contrastive margin on development
data. Keep the two equivalences distinct from identity and source permissions.

Freeze the backbone and its optimizer state during `prealign`. Route the
loss directly through the feature head. Test an explicit zero gate because
[the pinned engine](https://github.com/Mecca-Research/Modular-AI/blob/7eb944250eb344d4aa719adbce5783c6d4c08fef/BCIR%20Model%20Training/bcir-uc8b-slm-vs-opt-study/src/bcir_uc_slm_engine.c) replaces a
nonpositive `uc_gate_init` with a default. Verify zero contribution and
unchanged backbone bytes. Then ramp the gate from 0 to 0.25 and unfreeze
the feature parameters at 0.3× backbone LR. Compare joint, staged and
no-feature arms with the same total budget. Test zeroing only the *input*
contribution of continuation tokens unobserved in training, conditional on
causal fallback. Preserve the byte stream, tied output weights and ordinary
trained tokens. Report the proposed 80% homoglyph target separately from
non-ASCII next-token recall. Recheck R1 and R2 across all five splits.

## H2-B through H2-D · dependencies and gates

- **H2-B remains deferred** to driver and kernel work. Compare WY chunks
  of 32 and 64 with the scalar reference. Check gradients, recurrent state,
  exact restart and output parity before timing AVX2 decode. Treat 770.9
  to roughly 530 MiB R2 peak RSS and 1,116 to at least 1,350 R1 decode
  tokens/s as Xeon-host targets. Re-establish baselines on each machine.
- **H2-C, constrained decode.** Keep the original top-16 verifier as a
  baseline. A static 8,192-bit mask costs 1,024 bytes per state and can
  eliminate impossible tokens. IDNA context and bidi rules, cross-token
  NFC composition and identifier checks also depend on the prefix. Use
  tokenizer, generation, policy and verifier state in the cache key. Mask
  before selection, verify completed strings including EOS, and abstain
  when no legal transition remains. Count violations and refusals separately.
  Require zero invalid accepted strings across adversarial and split tests.
  A static bitset alone cannot guarantee full contract compliance.
- **H2-C, retrieval.** Keep SLM-2 eligibility and pricing ahead of search.
  SLM-3 checks `bcir_ai_q15_topk` against exhaustive legal rows on
  synthetic sets. Use SLM-4 canonical DER `LookupEnvelope` replay and
  the frozen SLM-5 projection. Compare no lookup, exact and shuffled
  lookup at one checkpoint. Reject revoked and mismatched generations.
  Recheck each new UC-9 script and use real Han spaces only at UC-10.
- **H2-D stays on hold.** Before a ~50M trial, pass the smaller screens,
  SLM-12 provenance and the memory and restart tests. Compare SLM-UC and
  a qualifying H2 with OPT-H1 as control on at least three paired seeds.
  Predeclare quality, state, latency and recall limits. Match actual target
  bytes and separately match wall time. Require exact optimizer resume,
  held-out scripts, passkeys at 512/1,024/2,048/4,096 positions, real
  prefill, stateful batch-one p50/p95/p99 and cost per accepted answer.
  Resolve crossed margins with additional seeds. Only a documented SLM-13
  GO permits consideration for `DecoderSpec` or `runtime/c/`.
