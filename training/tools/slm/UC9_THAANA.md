# UC-9 Thaana

The [Thaana profile](../../UNICODE_LANGREF.md#147-uc-9-thaana) admits the
50 assigned characters in U+0780–U+07BF. It preserves all eight earlier
catalogs and leaves Latin as the default. The fixed reader and the
separately fitted SLM-7 feature models answer different questions.

## Unicode and storage

| Measurement | Syriac control | Thaana |
|---|---:|---:|
| Generation | `g-196fe5442220e7fd` | `g-d8a3d1194d92af72` |
| Records | 5,153 | 5,203 |
| Blocks / parts | 41 / 57 | 42 / 58 |
| JSONL bytes | 4,877,875 | 4,922,869 |
| Manifest bytes | 124,100 | 125,635 |
| Joint statistics bytes | 68,536 | 69,125 |
| Populated / possible cells across 171 pairs | 3,849 / 11,691 | 3,891 / 11,970 |
| Locator bytes | 72,142 | 72,842 |
| DER bytes | 686,662 | 692,229 |
| Records per DER table | 4,096 + 1,057 | 4,096 + 1,107 |
| Remaining bytes under 1 MiB | 361,914 | 356,347 |

The [catalog gate](../unicode/repertoire_checks.py) rebuilds the postings,
numeric order, joint statistics and row digests. It checks the UCD,
JSONL and both DER representations against the same stable IDs. The
native C and C++ gate reads all 5,203 rows. Joining and display use
the Python reference. The catalog fits the existing schema.

The [Thaana tests](../unicode/hebrew_arabic_checks.py) pair each of the
39 letters with each of ten dependent vowels and sukun. A second
grapheme follows each pair. They check both grapheme boundaries and
word boundaries at all nine splits of each eight-byte sample. For
`ހައް`, the visual permutation maps to logical byte ranges [4, 6),
[6, 8), [0, 2), [2, 4). NFC keeps the marks in input order. The tests
also cover a leading mark, mixed-direction brackets, digits from two
sets, identifier checks, a strict IDNA round trip and generation mismatch.

## Frozen retrieval

The [transfer runner](hebrew_arabic_transfer.py) keeps the seven-profile
default and the eight-profile `--syriac` experiment. Use `--thaana` to
run all nine profiles with the original 4→16→2 reader, 12 panels and
two revisions. The first eight recheck all 51,144 earlier outcomes,
including their generation bindings, rankings, scores and logical spans.

Complete Thaana scalar coverage of both query fields rises from 0/16 to
16/16. The vocabulary has 5,405 IDs. The warm catalog open took
24.76 ms at the median of three reads. The Q15 query stayed
`[-5525, -22283, 17325, 15700]`. The Thaa filter changed from zero
matches to ten. Each top ten is checked against exhaustive scores and
its DER recording is replayed. The original reader already operated
on decoded UTF-8. Its answers were unchanged across all nine profiles.

| Ranked method | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 30 | 15 | 15 | 21.21 |
| Bigram | 0 | 32 | 16 | 16 | 22.37 |
| Structured | 32 | 32 | 16 | 16 | 22.26 |
| Hybrid | 32 | 32 | 16 | 16 | 24.36 |

A change counts only if the arm answers correctly on both source
revisions. The raw reader uses the frozen 0.5 threshold. The independent
selector requires the exact subject and relation in the ranked set and
replays the supporting bytes before releasing the value.

### Why one lexical answer is missing

For zero-based case 4 the lexical provider gives the same 128-component
vector to four rows. Subjects `ދިވެހި00` and `އައްޑޫ04` share a term
bucket. Swapping the two fields of either pair also leaves the bag of
terms unchanged. Rows 0, 2 and 21 fill the top three. The matching
row is 23. Both the reader and the exact selector abstain on each
revision. Structured and hybrid retrieval put the correct row first.

The [separate depth diagnostic](thaana_lexical.py) repeated both
revisions at k=3 and k=4 on Latin and Thaana. At k=4 both the reader and
exact selector returned 16/16 correct changes on each catalog, including
the missing row. All 128 depth probes are separate from the primary
counts. The study retains k=3. This diagnostic uses the same examples
and cannot establish the best depth on independent queries.

### Passages and access

The [notice panel](../unicode/thaana_notices.py) uses constructed labels,
including a flight code, a ferry departure, changed prices and a
library opening time. It tests missing sukun, a changed vowel length,
a visually similar flight code, negation, two word orders and qualifiers.
Across both revisions each provider cites 16/16 answerable passages,
clarifies 4/4 ambiguous queries, withholds 10/10 unsupported answers and
returns all four changed facts. Lexical ranks 10/16 targets first.
Bigram and hybrid each rank 14/16 first. The technical hybrid control
still cites 9/12 targets in its first three results.

Each profile contains 4,608 transfer cases and 960 transfer denials,
299 original passage decisions and seven sets of 165 notice outcomes.
The 63,198 total outcomes include the prior 51,144. All 14,220 denied
requests withheld both text and citations. The tests cover missing
grants, stale reads and revocations. Citation offsets index the original
logical UTF-8, including the exact vowel marks.

## Direct SLM-7 training

Use [the same split procedure](prealign_data.py) as the [earlier RTL
study](UC9_SYRIAC.md#direct-slm-7-experiment). Sort eligible scalars by
the digest of their UTF-8 spelling. Split the letters, marks and Latin
distractors before forming pairs. The 80 fit pairs and 24 held-out pairs
share no scalars. The label requires the same broad category and script.
Seeds 101, 202 and 303 each ran with the features off, shuffled and
correctly aligned. Each arm used 64 full-batch AdamW steps at width 32.

| Inputs | Correct pairs / 72 | Excluding identity / 54 | Fields / 720 | L1 MAE | L2 MAE | L3 MAE |
|---|---:|---:|---:|---:|---:|---:|
| Off | 52 | 34 | 277 | 0.1903 | 0.4000 | 0.4162 |
| Shuffled | 48 | 30 | 505 | 0.2539 | 0.3995 | 0.3747 |
| Correct | 67 | 49 | 719 | 0.2847 | 0.3322 | 0.3695 |

These are repeated measurements on the same 24 held-out pairs. All nine
fits classified the identity pairs correctly. With the right features,
the model classified 16/18 different-letter pairs, 15/18 letter-mark
pairs and 18/18 Latin distractors correctly. Field reconstruction uses
properties visible to the correct-feature arm. Mean absolute error
measures collation edit distance at each level. The feature-free control
had the lowest primary error. These results measure character properties
and give no evidence of improved fluency or general retrieval.

All nine fits resumed at step 32 with identical remaining losses, gradient
norms, final weights and optimizer moments. Reloading the safetensors
files reproduced the saved tensor digests. A second run reproduced all
nine fits byte for byte on the same host. The default run also reproduced all 27 earlier RTL fits byte for byte.
No passage trained the models.
The reader, decoder and four-layer GQA control remain fixed.

## Reproduction

Start from BCIR with Modular-AI next to it, including the studies from
`bcir-offline-rag-slm67` through `bcir-uc9-thaana`. Use fresh output paths.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-v1
python3 "$U/verify_unicode.py" --group thaana
python3 "$U/verify_unicode.py" --group thaana-notices
python3 "$U/native_build.py" --profile "$P" --out build/thaana-native
python3 "$U/verify_native.py" --built build/thaana-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/thaana-fits --thaana
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-nine --thaana
python3 "$S/thaana_lexical.py" "$A" build/thaana-lexical.json
python3 "$A/bcir-uc9-thaana/verify.py" --bcir . --replay build/uc9-nine \
    --training build/thaana-fits --lexical build/thaana-lexical.json
```

The Intel Xeon Platinum 8573C guest had a two-CPU quota and 8 GiB
memory limit. Training used one CPU thread, Python 3.12.14, PyTorch
2.8.0, NumPy 2.3.5 and safetensors 0.8.0. Times are indicative wall
times on that guest. Retrieval replay ignores elapsed time and peak
RSS. Exact weight replay depends on the CPU and numerical libraries.

**Next is UC-9 NKo.** Preserve all nine generations. Check RTL digits,
combining tone marks, joining, IDNA and logical byte citations. The
two tables leave 2,989 record slots and 356,347 bytes.
