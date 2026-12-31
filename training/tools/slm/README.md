# B1 transformer and UC-8b input experiment

For the subsequent hosted builds see [paired GQA and MPK](SLM45_RESULTS.md)
and [offline transfer, verified reasoning and pre-alignment](SLM67_RESULTS.md).
[UC-9 Greek and prose retrieval](UC9_RESULTS.md) keep the UC-8b reader frozen.
[UC-9 Cyrillic](UC9_CYRILLIC.md) repeats both controls and adds Cyrillic
and mixed-script panels. [Armenian and Georgian](UC9_ARMENIAN_GEORGIAN.md)
add separate generations, two notice sets and a three-script lookalike
panel. [Hebrew and Arabic](UC9_HEBREW_ARABIC.md) add RTL transfer,
bidi verification and two bounded DER pages. [Syriac](UC9_SYRIAC.md) adds
an eighth profile and a separate SLM-7 experiment on Hebrew, Arabic and
Syriac. [Thaana](UC9_THAANA.md) adds one profile and nine SLM-7 fits
with the same three seeds. [NKo](UC9_NKO.md) tests tone order and RTL
digits, repeats the training design and compares ten retrieval profiles.
[Devanagari](UC9_DEVANAGARI.md) adds three blocks, checks canonical
equivalents and compares eleven profiles. [Bengali](UC9_BENGALI.md) checks
two-part vowels and compares twelve profiles. [Gurmukhi](UC9_GURMUKHI.md) tests
addak and virama across thirteen profiles. [Gujarati](UC9_GUJARATI.md)
tests 1,225 conjuncts and compares fourteen profiles. [Odia](UC9_ODIA.md) tests
three two-part vowels and 1,444 conjuncts across fifteen profiles.
[Tamil](UC9_TAMIL.md) covers four vowel compositions, pulli and the
Tamil-only mark sample across nine fits. [Telugu](UC9_TELUGU.md) covers
two-part AI, fraction digits and 1,521 conjuncts. [Kannada](UC9_KANNADA.md)
covers recursive OO, 3,364 virama sequences and combined mark sampling.
[Malayalam and AIS-1](UC9_MALAYALAM.md) bind the original lookup
bytes, proposals, release decisions, stages and checkpoints to knowledge
epochs. [Sinhala and AIS-2](UC9_SINHALA.md) reproduce the lookup frontier
and compare reference, Python StreamPack and C results on twenty
profiles. [Thai and AIS-3](UC9_THAI.md) compare solo, batched and cached
execution on twenty-one profiles. [Lao and AIS-4](UC9_LAO.md) join
indexed rows and gate reader inputs by their ordered roles. [Tibetan and
AIS-5](UC9_TIBETAN.md) compare streaming text with scalar references,
the original B1 token IDs and 23 generations of the record profile.

This research template answers one question. Does attaching the character
records of the **current input token** improve next-token prediction when
the tokenizer, training windows, weights at initialization and arithmetic
are held fixed? The comparison isolates feature injection. A change of
tokenizer, trainable router or retrieval engine would need another experiment.

The [protocol](protocol.json) fixes the endpoints and the promotion rule.
The [SLM roadmap](../../SLM_ROADMAP.md#7-evaluation) owns the wider experiments.
The matching archive is `bcir-uc8b-b1-slm1-study` under
[Modular-AI model training](https://github.com/Mecca-Research/Modular-AI/tree/main/BCIR%20Model%20Training).
The archived source revision and all input digests matter when comparing runs.

## Why B1

The pinned [R1 and R2 study](https://github.com/Mecca-Research/Modular-AI/tree/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-asm-xeon-training-study)
shows B1 beating plain grouped-query attention on technical loss and
short-context decode. H1 performed better on general-language loss and
memory. B1 keeps every layer a conventional causal attention layer and
makes the input intervention easy to isolate. This is a workload choice.

| BCIR evidence | Choice for this screen |
|---|---|
| #832 and #833, factorization, quantized deployment and mixer studies | Keep tied full-precision weights. Separate deployment compression and recurrent mixers from the input experiment. |
| #834, #841 and #843, numerical contracts and precision studies | Freeze FP32 parameters and optimizer moments, FP64 loss and norm reductions. Check finite gradients and exact optimizer replay. |
| #835 and #837, throughput and footprint accounting | Record setup, input preparation, synchronized update time, resident memory, checkpoint and decode costs separately. |
| #836, #838 and #842, language and interface work | Use the merged C-backed runtime and verified DER reader. No external codec or unmerged interface is required. |
| #839 and #840, corrected scale study | Verify derivatives and score actual predictions. The correction supersedes the original comparison. |
| #844 and #845, CPU-specific measurements | Reuse the audited R1 B1 sources and BCIR's x86 kernels. Do not transfer AMX or Haswell throughput estimates across hosts. |

## Architecture

| Component | Setting |
|---|---|
| Decoder | 8 pre-normalized residual blocks, width 192, RMSNorm epsilon 1e−5 |
| Attention | 6 query heads, 3 KV heads, head width 32, causal RoPE base 10,000, QK normalization and sigmoid output gate |
| Feed-forward | SwiGLU, hidden width 448 |
| Vocabulary | 8,192 slots, tied embedding and output weights |
| Trainable parameters | 4,820,672 in every arm, dense and active including the output projection |
| Fixed feature table | 8,192 × 192 FP32 values, 6 MiB for either feature arm, zero bytes for plain |
| Training | Batch 4 × 256 targets. AdamW, peak LR 0.002 from R1, 10-step warmup then cosine toward one tenth of peak. Betas 0.9 / 0.95, decay 0.1 and global gradient clipping at 1 |
| Execution | Two-worker BCIR tensor pool, one study instance per process, Linux x86-64 with AVX2, FMA and F16C. No process shares a mutable instance. |

`native.py` checks three external source hashes before compiling the R1
engine. It adds the same read-only input hook to the full forward and
cached decode paths. The hook adds `F[token]` to `E[token]` before the first
block. The classifier still uses `E`. Since `F` is constant, its addition has
identity derivative with respect to `E`. No extra gradient or optimizer
state is needed. The adapter calls BCIR's tensor and AVX2 units with their
manifest options. Only use this local research harness with trusted inputs.

- **plain** uses the original token embedding and no feature lookup.
- **unicode** uses the verified UC-8b row for each token. Category, script
  or MIXED, block, worst IDNA status, first identifier status and the pair
  (max combining class, scalar count) each get a deterministic 24-bit code.
  The two other fields use the low 24 bits of the first UCA primary and
  confusable class. A bit becomes ±0.006. Han remains absent.
- **shuffle** permutes entire rows within groups of 256 tokens sorted by
  training frequency and then token ID. It keeps table size, row norms and
  lookup cost. The stored permutation is identical across seeds.

The frozen row is a deterministic function of the token spelling. It adds
an inductive bias, no information about the next token. It cannot consult a
document, a future boundary, an oracle label, a database search or a model
answer. It also cannot disambiguate two uses of the same spelling.

## Inputs and limits

`prepare.py` reads Markdown from the pinned BCIR #851 Git tree. It assigns
documents to research and systems groups, partitions each by a stable
salted path hash, normalizes using BCIR's Unicode 17 tables, drops paragraphs
outside the verified repertoire and removes whitespace-equivalent duplicates
in train, development, test order. Windows remain inside a document. Reject
a window if either aligned 128-target half was seen earlier. This rule cannot
exclude every overlapping phrase or paraphrase. Offsets in `data.npz` refer to
the filtered normalized document. `aligned` separately maps normalization,
including compositions, reordering and CRLF, to the contributing raw ranges.

The UC-8b generation is `g-10d1b427d12456d1`. The scalar inventory comes
from its 2,285 DER records. The v2 record profile keeps the four special
IDs and byte IDs 4 through 259. The first merges construct the UTF-8
spellings of admitted scalars. Internal prefixes cannot be exposed.
Learn the remaining pairs on training runs only, with canonical substring
admission and a 64-byte token cap. Refuse unsupported scalars, v1 or
unbound base tokenizers and stale receipts. The empty control list reserves
no curriculum IDs. This profile is local to the laboratory. It changes no
deployed tokenizer, BCIRQ8 format, installed wheel contract or training rail.

Loss, top-k and rank use all 8,192 logits, including internal positions.
Only generation masks out unexposable or non-normalized entries. BPB divides
total next-token NLL by log(2) and the exact byte length of scored targets.
The initial prompt token of each window is excluded. The main test mixes
32 research and 32 systems windows equally by target count. An additional
diagnostic selects up to 64 disjoint held-out windows by non-ASCII target
count alone. Keep it separate from the primary test. The original #845
shards were local caches. `audit.py` replays the archived merge ranks on the
new target bytes to measure fragmentation. Historical losses are not controls.

## Decision from the paired run

Keep B1 plain as the reference. At 163,840 targets per seed, Unicode
raised average top-1 by 0.20 percentage points over plain and 0.08 over
shuffled. Both intervals included zero. Bits per byte improved on all three
seeds. The original decode measurement missed the throughput floor and
a balanced timing repeat was variable. All arms missed all 65 non-ASCII
targets in the primary test and all 462 in the separate diagnostic. Increase
training coverage and reserve a multilingual test before drawing conclusions
about language support. See the archive for the individual predictions,
exposure counts, both timing series and decision thresholds.

## Follow-up experiments

[H2-A0 and the original calibration plan](H2_NEXT.md) lead to
[H2-A1 and H2-A2 results and reproduction](H2_RESULTS.md).
The four-layer GQA reference reached 61.76% recall. The staged
H1 transfer model reached 71.67% on the two-choice homoglyph task.
Keep the control for further testing. No hybrid met the promotion gates.

## Reproduce

Use the complete BCIR tree with commit `1b2f645b82ce7d80688c19f99cac8663624c507a`
available to `git show`. Supply a sibling Modular-AI checkout containing
`BCIR Model Training/bcir-asm-xeon-training-study` at `6c5218f1`. Use a
trusted development host with GCC, pthreads, Python 3.12 and NumPy 2.3.5.
The conformance gate itself requires neither the external engine nor NumPy.

```bash
python3 training/tools/unicode/verify_unicode.py --group slm-1
python3 tools/testing/red_sweep.py --faults tools/testing/faults/training-slm.json
python3 training/tools/slm/run.py --modular ../Modular-AI train --out build/paired
```

The runner requires an empty destination. It builds the UC generation,
checks gradients, prefix causality, KV parity and the zero-feature control,
trains all nine runs sequentially, scores both budgets, reconciles the
saved predictions and audits repertoire coverage. Seeds 101, 202 and 303
rotate the three arms. Compare the same seed across arms. The time budget
uses the first full update crossing 60 training seconds. A host finishing
all 160 steps earlier cannot supply this endpoint and the harness reports
the missing budget. Clock readings and the step crossing the budget are
host-dependent.

To repeat the additional decode diagnostic after a fresh training run,
use `OUT=build/paired python3 training/tools/slm/repeat_decode.py`. It
checks that each continuation still matches the original evaluation.
To recompute the tables from a copy of the archive without recompiling,
set `OUT` to that copy and run `python3 training/tools/slm/summarize.py`.

For an archived run, point `--archive` at the directory containing
`data.npz`, `tokenizer.json` and the seed directories. Both raw local FP32
files and the six lossless gzip pieces per archived checkpoint work.
The loader checks lengths and hashes before using weights.

```bash
python3 training/tools/slm/run.py --modular ../Modular-AI generate \
  --archive "../Modular-AI/BCIR Model Training/bcir-uc8b-b1-slm1-study" \
  --arm unicode --seed 101 --prompt "A compiler can " --tokens 32
```

[SLM-2](../unicode/LOOKUP.md) binds the approved source mask before pricing.
[SLM-3](../unicode/LOOKUP.md#exact-shard-fusion) checks exact fusion.
[SLM-4](../unicode/LOOKUP.md#replay) checks DER replay.
[SLM-5](../unicode/LOOKUP.md#projection) binds the learned projection.
The [paired GQA and MPK/GQA results](SLM45_RESULTS.md) include the
cost model, kernel selection, raw evidence and reproduction instructions. Compare exact lookup, shuffled rows and
no lookup on a fixed checkpoint after the replay gate. Keep four-layer GQA
as the recall reference. The [staged transfer follow-up](H2_STAGED.md)
isolates category loss and input zeroing without retrieval.
