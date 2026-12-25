# H2-A1 and H2-A2 results

**Keep four-layer GQA as the recall control.** The four-layer 3:1 model
learned some Unicode transfer after pre-alignment, yet its separate recall
probe remained near chance. No hybrid qualified for scaling. The
[follow-up experiment](H2_STAGED.md) tests new characters and seeds.
[SLM-2](../unicode/LOOKUP.md) now handles eligibility and pricing separately.
Hardware work remains deferred.

[Modular-AI #244](https://github.com/Mecca-Research/Modular-AI/pull/244)
contains `BCIR Model Training/bcir-h2-a1-a2-study`. It stores the job
schedules, hardware, input hashes, per-update logs, individual answers,
inference weights, independent checks and the development ablations.
The primary experiments contain 24 runs each. The 12 development fits,
nine feature controls and 12 tokenizer fits are separate. No checkpoint
here establishes exact training resume.

## A1 · depth and width

[The original plan](H2_NEXT.md#h2-a1--run-the-control-grid) fixed the 24
jobs. We used the original [Modular-AI engine](https://github.com/Mecca-Research/Modular-AI/tree/7eb944250eb344d4aa719adbce5783c6d4c08fef/BCIR%20Model%20Training/bcir-uc8b-slm-vs-opt-study)
for all of them. Three seeds per row, 260 updates per seed, 96 episodes
per task and 672 answer positions per run give 6,240 updates and 16,128
answers. Percentages average the four task accuracies equally per seed.
SD is the sample SD across seeds in percentage points. State includes
mixer storage plus history at 4,096 tokens.

| Depth × width | Mixer | Single | Four pairs | Swap | MQAR | Mean ± SD | State ratio | Constant seeds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 × 64 | GQA | 78.47 | 23.96 | 79.86 | 13.63 | 48.98 ± 17.37 | 1.00× | 0 |
| 4 × 64 | 3:1 | 6.60 | 7.29 | 6.25 | 6.86 | 6.75 ± 0.68 | 7.19× | 3 |
| 4 × 128 | GQA | 100.00 | 29.51 | 99.31 | 18.23 | **61.76 ± 0.57** | 1.00× | 0 |
| 4 × 128 | 3:1 | 6.94 | 5.21 | 4.86 | 7.90 | 6.23 ± 0.48 | 7.39× | 3 |
| 12 × 64 | GQA | 37.15 | 18.75 | 27.78 | 8.68 | 23.09 ± 13.66 | 1.00× | 1 |
| 12 × 64 | 3:1 | 6.60 | 7.29 | 6.25 | 6.86 | 6.75 ± 0.68 | 7.46× | 3 |
| 12 × 128 | GQA | 47.92 | 16.32 | 43.40 | 10.76 | 29.60 ± 19.56 | 1.00× | 1 |
| 12 × 128 | 3:1 | 6.60 | 3.82 | 4.51 | 8.07 | 5.75 ± 0.37 | 7.53× | 2 |

All 12 overlapping A0 fits reproduced the compressed weights, predictions
and non-timing step fields exactly. All six original reference scores
agreed to published precision. Eleven of 12 H1 runs and two of 12 GQA
runs returned one ID throughout evaluation. Uniform guessing among
the 16 allowed answer IDs would score 6.25%.

### Development checks

We reloaded every model on a new episode stream and trained the two
planned GQA ablations at each 12-layer width. The first halves the peak
rate to 0.0015 on the identical training stream. The second doubles the
budget and rescales warmup and cosine decay. The development seed stream
is shared across columns and differs from the original evaluation.

| GQA width | Original fit on fresh episodes | Half rate | 520 updates |
|---|---:|---:|---:|
| 64 | 19.66% | 34.96% | 44.25% |
| 128 | 29.04% | 46.07% | 45.57% |

The generator checks the supervised positions, the preceding query
marker and the following answer. The original 260-step gradients exceeded
the clip threshold on every step. In the 12 × 128 H1 replay the mean
top-two logit gap was 0.033, compared with 1.029 in the four-layer,
width-128 GQA control. H1's last ten losses per task at 12 × 128 were
2.802, 2.785, 2.809 and 2.786 nats, close to ln(16). These diagnostics
do not establish a single cause. Neither 12-layer GQA shape passed
the 50% mean and zero-collapse rule. We did not repeat the ratio sweep.
Before the next mixer trial, test clipping and warmup independently at
12 × 128 and confirm any successful setting on new seeds and episodes.

## A2 · staged transfer

The [revised peer study](https://github.com/Mecca-Research/Modular-AI/tree/edd2652209dcc70735229195ecdbd94b5df36cf0/BCIR%20Model%20Training/bcir-uc8b-slm-vs-opt-study)
restored the complete four-layer transfer cycle. Our [native bridge](h2_native.py)
pins that manifest, regenerates both LUTs from the frozen 8,192-token
vocabulary and verifies both digests. It compiles a temporary input and
gradient hook on OPT-B1 or OPT-H1 with the built-in feature path off.
Both the full forward pass and cached decode receive the same residual.
The tied output projection retains its own gradients. Each run starts
from a fresh four-layer width-128 model. B1 uses four GQA layers,
H1 uses three GDN-2 layers then one NoPE-MLA. The FF widths are 176 and
128. These are transfer models, separate from the A1 checkpoints.

[The tabular adapter](h2_features.py) trains six category embeddings,
12 properties and two signed 24-bit projections with a 31-way category
head. The native live category is a flag-based approximation. Pair
construction uses the full UTS #39 LTR skeleton and full UCA level-1
sequence in separate triplet losses. Each term is the positive part of
the margin plus squared positive distance minus squared negative distance.
The two equivalences never confer identity or access rights.

- Assign scalars by script before pairing. Hold out the transfer characters
  from pre-alignment. Train, development and test contain 1,477, 471 and
  523 distinct scalars. Variants can share a relation with training bases.
  The test measures transfer to new characters within known relations.
- Select from 0.05, 0.20 and 0.50 on seed 71 by development triplet
  ranking. The selected margin was 0.50. The primary seeds are 101,
  202 and 303. All conditions have 80 optimizer ticks at batch 8 × 16.
- Off uses 80 ASCII updates. Joint uses 80 with concurrent alignment
  in the first 16. Staged uses 16 alignment-only updates at 0.003 with
  byte-identical backbone weights, moments and step, then 64 ASCII updates.
  The first 64 ASCII batches are shared. The budget matches update count.
  Backbone exposure and compute differ.
- The staged contribution ramps from zero to 0.25 over 16 backbone
  updates. The feature LR is then 0.0009 throughout backbone training,
  0.3 times the backbone rate. The category term during ASCII training
  has weight 0.05. The extra controls disable category supervision in
  both phases while keeping both margin losses.
- Zero removes only the unseen final continuation token's input embedding
  at successful scalar completion. All six staged versus staged-zero
  checkpoint pairs were byte-identical. The comparison isolates inference.
  Shuffling deranges completed character inputs within train and held-out
  partitions, keeping the causal resolver and original labels fixed.

### Held-out answers

Each character appears once per task per seed in an isolated frame.
The 42 clean ASCII examples are seen classes. The 26 accent and 20
homoglyph examples use two choices. The 22 property examples use four.
The full column scores the same homoglyph labels against all 8,192 logits.
The sample is small and the same characters recur across seeds.

| Model | Condition | Clean % | Accent % | Homoglyph % | Full % | Property % |
|---|---|---:|---:|---:|---:|---:|
| GQA | Off | 100 | 46.15 | 50.00 | 33.33 | 30.30 |
| GQA | Joint | 100 | 64.10 | 60.00 | 60.00 | 51.52 |
| GQA | Staged | 100 | 73.08 | 65.00 | 65.00 | 57.58 |
| GQA | Staged + zero | 100 | 74.36 | 63.33 | 63.33 | 63.64 |
| H1 | Off | 100 | 53.85 | 50.00 | 16.67 | 18.18 |
| H1 | Joint | 100 | 52.56 | 56.67 | 40.00 | 31.82 |
| H1 | Staged | 100 | 75.64 | **71.67** | 66.67 | 62.12 |
| H1 | Staged + zero | 100 | 67.95 | 66.67 | 66.67 | 59.09 |
| H1 | Staged + zero, shuffled | 78.57 | 53.85 | 41.67 | 21.67 | 24.24 |
| H1 | Staged + zero, no category loss | 99.21 | 92.31 | 76.67 | 63.33 | 71.21 |
| H1 | Staged + zero, shuffled, no category loss | 100 | 56.41 | 43.33 | 11.67 | 24.24 |

No three-seed mean reached 80%. Staged H1 scored 70%, 55% and 90%.
Masking unseen continuation inputs helped only seed 202 in that comparison.
The extra margin-only control improved two-choice accuracy at the expense
of unrestricted accuracy. Repeat the category-loss × zeroing comparison
on new characters before adopting either change. Top-one and top-five
next-byte hits were zero on the 50 distinct multibyte characters in each
run. Only the lead byte is visible at that point and the training loss
supervises class labels. This is a different task from next-token LM
training or general Unicode support.

### Tokenizer control and larger runs

[The no-feature control](h2_bytes.py) crosses two frozen tokenizers, two
learning rates and three seeds. It trains on 8,191 identical NFC+LF bytes
in 512 short spans, with 64 updates per fit. Both selected 0.002 on a
separate development set. Each test span starts with a space context and
scores every target byte. General and technical spans use separate BCIR
documents. The three challenge sets are synthetic. The source spans
are tiny and tokenizer fitting corpora may overlap their vocabulary.

| B1 tokenizer | LR | General | Technical | Unicode-rich | Diacritics | Homoglyphs |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0.002 | 4.1920 | 4.6049 | 8.6231 | 9.3911 | 9.2907 |
| UC v2 | 0.002 | 4.0967 | 4.5870 | 8.5967 | 9.2846 | 9.3430 |
| Raw | 0.0035 | 4.2310 | 4.6598 | 8.6873 | 9.4214 | 9.3441 |
| UC v2 | 0.0035 | 4.1226 | 4.6253 | 8.7796 | 9.4830 | 9.5461 |

Lower bits per byte is better. The matched-rate result depends on the
split. The independent recheck of the revised peer R1 and R2 logs in
#244 covers all five splits. At R1 the hybrid led SLM-UC on general,
technical and Unicode-rich text. SLM-UC led on diacritics and homoglyphs.
At R2 SLM-UC led the hybrid on all five. Those are archived peer estimates
using different exposure and host settings. We did not train new R1 or R2
models. The next larger run would need matched held-out bytes, independent
seeds and working recall controls.

## Reproduce

Use the Linux x86-64 host requirements in [the A1 instructions](H2_NEXT.md#h2-a1--run-the-control-grid).
Set `PEER` to the original study directory at `7eb94425` and `REVISED`
to the revised study at `edd26522`. Both directories have the same name
under `BCIR Model Training` in Modular-AI. The tokenizer control reads
BCIR Git object `1b2f645b82ce7d80688c19f99cac8663624c507a`. Use full history.
The UC builder needs the vendored Unicode sources and a C/C++ toolchain.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 training/tools/slm/h2_recall.py --stage calibration \
  --peer "$PEER" --out build/h2-a1
python3 training/tools/unicode/native_build.py --shift 6 --opt O3 --out build/uc-h2
python3 training/tools/slm/h2_transfer.py --peer "$REVISED" \
  --bundle build/uc-h2 --out build/h2-a2
python3 training/tools/slm/h2_bytes.py --peer "$REVISED" \
  --bundle build/uc-h2 --out build/h2-bytes
python3 training/tools/slm/h2_check.py --transfer build/h2-a2 \
  --bytes build/h2-bytes --out build/h2-analysis
```

Use empty destinations for training. The checks cover complete cycles,
finite differences, 34 partial BPE prefixes including `721,141` for ∉,
long Han text, split combining sequences and CRLF. Corpus preparation
uses one-shot BCIR NFC+LF. The largest absolute cached versus full
logit difference was 0.000108. All constrained answers agreed. Before
scoring, reload freshly trained weights with the recorded SHA-256.
Seven single-file mutation checks reject stale shards, LUTs, engine
metadata, schedule inputs and weights. No new runtime or SLM-2 behavior
ships with this experiment.
