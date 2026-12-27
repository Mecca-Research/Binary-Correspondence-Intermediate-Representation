# Offline retrieval, transfer and SLM-6/7

**Next slice — UC-9 Greek.** Preserve the 2,285-row UC-8b control. The
Greek probe used Unicode 17 normalization and UTF-8 spans with nine Greek
scalars outside that catalog. It did not build a Greek database or train
Greek character embeddings. Repeat these exact questions under a separate
Greek generation before expanding the decoder.

## Retrieval at fixed weights

The [service](../unicode/offline_rag.py) consumes validated UTF-8 TSV
captures. One line contains a subject, a relation and a value. The same
file interface covers a user file, a download and a previously saved
URL response. Byte offsets are zero-based and end-exclusive in the
original capture, including any earlier CRLF or multibyte characters.
The registry owns the revision, digest, organization, purpose, grant
and freshness window. It checks the exact bytes at publication.

Only the trusted host holds the index and raw results. For each reader,
expose `Reader.ask(subject, relation)` with fixed service limits. Retrieval
applies the live mask before ranking, fetches authorized records, records
a DER [LookupEnvelope](../unicode/LOOKUP.md#replay) and replays after
the proposal. Use `Reader(published, authority, propose=frozen_reader(path, pin))`
for learned selection, with the host's expected model digest and local
`reader.json`. The optional callback sees only authorized top-k facts.
The default extractor selects exact fields. Reject altered receipts. Return only a supported answer,
its citation and envelope digest, or abstain. A conflicting eligible value
for the same key blocks release even when it falls below k. That check
costs a scan of the admitted rows on a supported answer. The current
implementation targets small local collections. Preserve the same
conflict semantics if a covering index replaces the scan.

The [experiment](transfer.py) fits a 4→16→2 supervised MLP to 256 ASCII
query/row pairs for 100 AdamW steps. It sees four character-bigram Jaccard
similarities between the two query and two record fields. It cannot
see the answer value, a row number or the gold label in its inputs.
It selects the highest probability at or above 0.5 and copies that row's
value, or abstains. The verified extractor independently matches both
normalized fields before replay. An answer switch requires the correct
old **and** new value with the same weight digest. These are structured
extraction results. They do not establish free-form model grounding.

Each script has 16 unseen identifiers, three held-out sources, 48 rows
per revision and two revisions. A reversed subject/relation row occurs
before every target to expose order-insensitive retrieval. Keys use the
packaged NFC and full case fold. Lexical uses 128 hashed term counts.
Dense uses a fixed 128-wide signed projection of character bigrams.
Neither bag tracks field order. Structured assigns distinct halves of the
vector to the two fields. Hybrid sums the dense and structured squared
Q15 distances. All four use exact reference search at k=3. Timings
include admission, ranking, reader, support check and replay on one CPU
thread. They exclude publishing and training.

| Script | Retrieval | First / 32 | Top three / 32 | Raw switches / 16 | Verified switches / 16 | Median ms |
|---|---|---:|---:|---:|---:|---:|
| Latin | Lexical | 0 | 32 | 16 | 16 | 36.30 |
| Latin | Dense | 0 | 32 | 16 | 16 | 34.16 |
| Latin | Structured | 32 | 32 | 16 | 16 | 37.37 |
| Latin | Hybrid | 32 | 32 | 16 | 16 | 39.08 |
| Greek | Lexical | 0 | 28 | 14 | 14 | 38.05 |
| Greek | Dense | 0 | 32 | 16 | 16 | 38.74 |
| Greek | Structured | 32 | 32 | 16 | 16 | 39.03 |
| Greek | Hybrid | 32 | 32 | 16 | 16 | 42.38 |

Both readers abstained on every empty, length-matched shuffled, wrong
subject, wrong relation and reversed-only panel. Moving the correct row
from first to last preserved 16/16 switches in both scripts. No stale
answers occurred. Across both scripts 64 ungranted, 64 stale and 32
revoked requests returned zero answers or citations. Peak process RSS
was 397,308 KiB including Python, PyTorch and table generation.
The lexical failures reproduce a term bucket collision. Keep structured
lookup for explicit keys. Test paraphrases, ambiguous subjects, natural
documents, mixed scripts, independent source paths and more relations
before paying for a second space. The small controlled panel gives no
evidence for a hybrid advantage over structured retrieval.

## SLM-6

[VerifiedSearch](../unicode/verified_search.py) binds all eleven source
manifests and re-encoded DER to one opened generation. Callers select a
named policy. The collation callback requires equal full three-level keys.
The security callback requires an admitted identifier whose skeleton
differs from the reserved name. IDNA requires successful nontransitional
ToASCII with strict flags and DNS lengths and the expected ASCII result.
A proposer emits strict UTF-8 byte candidates. Scores break ties only
inside the accepted set. The wrapper returns `accepted`, `no-valid` or
`exhausted` and withholds rejected text. Both proposal orders, both score
orders, invalid UTF-8 and budget failures are checked without PyTorch.

## SLM-7

The [input adapter](../../../bcir/hosted/training/prealign.py) sums five
learned tables with the current token embedding and the repeated 16-bit
least-significant-bit-first ±1 code of the primary weight. Special tokens
and incomplete bytes add zero. A checkpoint is bound to the feature
rows, generation, tokenizer and code spec. The [ledger](../../../bcir/hosted/training/pipeline.py)
admits data → tokenizer → prealign → pretrain and retains the original
direct tokenizer → pretrain edge.

[Targets](prealign_data.py) use complete UCA keys. Measure unit edit
distance separately on the sequences at levels 1, 2 and 3. A first
primary weight alone cannot separate a from æ. Two label bits encode
same broad category and script, and distinct scalars with the same
lowercase mapping. This is an orthographic proxy. The router is a
`HostedSmallModel` MLP over static one-hot columns and primary bits.
Freeze it after 64 supervised updates. Routing adds KL divergence to its
distribution during alignment. All arms also train the five column
heads and joint label head with cross-entropy, three distances with
smooth L1, and a UTS #39 skeleton contrastive term with margin 0.5.

[Paired experiment](prealign.py) uses seeds 101, 202, 303, 512 fit pairs,
128 held-out pairs and disjoint scalar IDs. Each fit trains 64 full-batch
updates and restarts from step 32 in a new model and optimizer. All 18
restarts reproduced the remaining losses, gradient norms, final tensor
digest and AdamW moments exactly. Frozen routers scored 128/128 on all
three seeds. Counts below pool repeated questions across seeds. The
record heads reconstruct visible input fields. These numbers measure consistency. Language generalization remains untested.

| Features | Router teacher | Joint labels / 384 | Record fields / 3840 | L1 MAE | L2 MAE | L3 MAE |
|---|---|---:|---:|---:|---:|---:|
| Off | Off | 185 | 1299 | 0.4847 | 0.5602 | 0.4748 |
| Off | On | 183 | 1335 | 0.4857 | 0.5614 | 0.4677 |
| Shuffled | Off | 200 | 2174 | 0.4999 | 0.5818 | 0.4872 |
| Shuffled | On | 196 | 2149 | 0.5015 | 0.5785 | 0.4645 |
| True | Off | 382 | 3833 | 0.2699 | 0.3625 | 0.4909 |
| True | On | 381 | 3833 | 0.2654 | 0.3589 | 0.4876 |

Keep true features and the direct arm as the simpler control. Routing
slightly lowered mean distance errors within the true-feature arm but
lost one joint label. Tertiary distance remains weak. Keep four-layer
GQA as the independent recall baseline. No decoder, native kernel or
architecture promotion follows from this table experiment.

## Reproduction

From a BCIR checkout on Linux with the CPU model dependencies installed,
use an empty output directory. The evidence archive in Modular-AI is
`BCIR Model Training/bcir-offline-rag-slm67`.

```sh
export PYTHONPATH=.:training/tools
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 training/tools/slm/transfer.py /tmp/slm67
python3 training/tools/slm/prealign.py /tmp/slm67/prealign
python3 training/tools/slm/verify_transfer.py /tmp/slm67
python3 training/tools/unicode/verify_unicode.py --group offline-rag
python3 training/tools/unicode/verify_unicode.py --group reasoning
python3 training/tools/unicode/verify_unicode.py --group prealign
python3 training/tools/verify_ml_components.py --require-torch
```

Local environment was Debian 13 x86-64, Linux 6.18.64, AMD EPYC 9V74
(family 25, model 17, stepping 1), nine visible logical CPUs 0–8,
10,206,448 KiB visible RAM, Python 3.12.16, torch 2.8.0+cpu,
NumPy 2.3.5 and safetensors 0.8.0. The model runs used one thread and
no GPU. Latency is indicative on this virtual host. Cross-host checks
compare integer codes and labels. Floating-point resume is local to the
same software and hardware environment.
