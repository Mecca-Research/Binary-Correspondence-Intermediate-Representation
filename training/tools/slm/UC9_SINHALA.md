# UC-9 Sinhala and AIS-2 lookup programs

The [Sinhala profile](../../UNICODE_LANGREF.md#1418-uc-9-sinhala) adds
111 assigned characters. AIS-2 turns lookup into a scheduled StreamPack.
On the [frozen baseline](../../plans/baseline-v1.json), all 984 decisions
and 6,720 candidate records agree. Two execution paths reproduce the
same distances, rows and fetched records. The frozen reader is then
evaluated on 2,560 scheduled Sinhala requests across twenty profiles.

## Catalog

| Measurement | [Malayalam](UC9_MALAYALAM.md) | Sinhala |
|---|---:|---:|
| Generation | `g-e3cfb13698cbb680` | `g-a5bd0b5916e233e1` |
| Records | 6,176 | 6,287 |
| Blocks / parts | 54 / 70 | 56 / 72 |
| JSONL bytes | 5,796,343 | 5,897,017 |
| Manifest bytes | 147,810 | 151,167 |
| Joint statistics bytes | 79,904 | 81,351 |
| Populated / possible cells over 171 pairs | 4,692 / 15,468 | 4,770 / 15,913 |
| Locator bytes | 86,464 | 88,018 |
| DER bytes | 804,062 | 817,986 |
| Page counts | 4,096 + 2,080 | 4,096 + 2,191 |
| Spare slots / bytes | 2,016 / 244,514 | 1,905 / 230,590 |

The scalar vocabulary contains 6,513 IDs. The median of three
warm catalog opens was 34.04 ms. Keep a compatible sharding plan
ahead of Hangul. Even its syllables alone exceed the two-page cap.

The 91 BMP records include 59 letters, six nonspacing marks, fifteen
spacing marks, ten Lith digits and Kunddaliya. The other twenty are
supplementary archaic numerals. The [Unicode checks](../unicode/sinhala_checks.py)
cover all four canonical vowel signs. Each sign spelling follows every
letter at every UTF-8 split. Recursive OO preserves the three source
ranges of E + AA + AL-LAKUNA. U+0DCA extends the first grapheme of a
letter pair. All 3,481 ordered pairs yield two graphemes and one word.
IDNA admits contextual joiners after U+0DCA. The restricted identifier
profile refuses them. The collator yields 3,033 primary groups and
520 primary ignorables.

## SLM-7 fits

The [sampler](prealign_data.py) orders stable characters by the SHA-256
of their UTF-8. The Tamil and Kannada rule pools Mn and Mc because
six Mn cannot supply ten disjoint mark slots. Training uses 20 letters,
eight marks and 20 Latin distractors in 80 pairs. Evaluation uses six
other letters, U+0DCF and U+0D81 and six other distractors in 24 pairs.
The positive label requires the same script and broad category.

| Features | 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 17 | 16 | 17 | 50 | 32 | 251 |
| Shuffled | 14 | 13 | 18 | 45 | 27 | 513 |
| Aligned | 24 | 23 | 23 | 70 | 52 | 696 |

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2363 | 0.5388 | 0.4969 |
| Shuffled | 0.2560 | 0.4547 | 0.3746 |
| Aligned | 0.2551 | 0.4099 | 0.3168 |

Both aligned misses occurred on pairs of different Sinhala letters.
The aligned features improve secondary and tertiary error. Feature-off
gives the lowest primary error. Each seed sees the same 24 evaluation
pairs. The field head can reconstruct properties already exposed in
its input. These measurements concern routing and reconstruction.
They provide no estimate of open-domain language proficiency.

All nine width-32 fits take 64 full-batch AdamW steps. Resume at step
32 reproduces the optimizer state and final weights. Independent runs
match byte for byte. The 126 earlier fits remain separate controls.

## Frozen reader and access checks

The [transfer study](hebrew_arabic_transfer.py) retains the 4→16→2
reader. Across 23 authored panels it evaluates the same questions at
two revisions. Full scalar support for both Sinhala query fields goes
from 0/16 to 16/16. The reader already sees decoded UTF-8. The profile
change preserves rankings, proposals and release decisions. The frozen
Q15 projection `[-5525, -22283, 17325, 15700]` with `script=Sinh` returns
U+0DE6–U+0DEF in order only on the twentieth catalog.

| Sinhala search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 30 | 15 | 15 | 26.99 |
| Bigram | 0 | 32 | 16 | 16 | 24.90 |
| Structured | 32 | 32 | 16 | 16 | 28.10 |
| Hybrid | 32 | 32 | 16 | 16 | 28.66 |

These timings include retrieval, reader and release replay on the
original path. For `කොස්ගම෦෮` and `නගරය` the lexical representation
ties rows 36, 38, 39 and 41. Row 41 is fourth and the reader abstains
at both revisions. The [separate depth study](thaana_lexical.py)
recovers 30/32 at depth three and 32/32 at depths four and eight.
The primary experiment retains depth three.

All 32 exact single-row proposals clear the reader threshold and
none of the 96 reversed, shuffled or wrong-relation controls does.
Additional district labels expose a failure. With bare district names
and `දිස්ත්‍රික් ලේකම්`, the reader also accepts seven of eight alternatives
with `අතිරේක දිස්ත්‍රික් ලේකම්`. Appending `දිස්ත්‍රික්කය` to the subject
drops exact acceptance from 8/8 to 0/8 for that relation. The separate
`ප්‍රධාන නගරය` panel retains 8/8 in both conditions. In the controlled
overlap probes, exact acceptance drops from 16/16 to 0/16 at two shared
bigrams. These are isolated proposal tests. Verification still requires
an exact authorized pair and a current citation before release.

[Timetable captures](../unicode/sinhala_notices.py) preserve split
vowels, line endings and source byte offsets. Each method ranks the
target first 14/16 times and cites it 16/16 times. Four answers change
on update, four cases remain ambiguous and ten require abstention.
Each profile has 8,832 transfer cases, 1,840 transfer denials, 299
previous passage cases and eighteen sets of 165 notice outcomes.
Across 278,820 outcomes the earlier 252,928 controls remain intact.
All 65,700 denied requests withhold text and citations. These counts
include repeated profiles.

## Executable lookup

The [parity gate](../unicode/query_checks.py) reconstructs all 2,215
chunks and their lexical-hash-v1 vectors. The updated [cost guide](../../llvm/22-bcir-approach/02-what-k-bcir-prices.md)
changes the corpus fingerprint. Rebuilding the baseline changed only
that fingerprint. All stored decisions and group counts are unchanged.
The 49 knowledge epochs bind the updated baseline digest. For each of
29 public requests it evaluates three availability sets, two column
storage states and four objectives. The pinned baseline records
selection decisions without a query vector. For the row comparison
the gate encodes `BCIR training` followed by the request name with
hyphens replaced by spaces. The independent reference expands squared
distance as a dot product. Both program paths sum squared differences.

The twelve packed fixtures run across three availability sets, four
objectives and two temperatures. These include a cold kernel, sharded
and protected cascades, empty grants and sums on either side of the
1,024-result native limit. Every candidate is checked in declaration
order. The comparison includes refusal rules, all twelve cost axes,
eligibility, the winner and ranked handles. The packed path also checks
actual shard scans and realized costs against the reference. A grant
expiring after C scoring blocks the late fetch. A separate check requests
2,048 results from a 2,048-row shard with zero, one and 1,024 eligible
rows. The C kernel checks the eligible population for wide requests.
An over-limit dense request still fails.

The [planner](../../../bcir/kbcir/query.py) prices legal alternatives.
[GEM+](../../../bcir/gem/query.py) selects, schedules and hydrates
six existing dispatch operations. After a canonical DER round trip
the Python executor and [C twin](../../../runtime/c/bcir_ai_kernels.c)
run the commands. Both exact solvers close their finite dispatch
objectives at TMSAO-1. These proofs cover the declared x86 AVX2
planning model. They do not establish optimal wall time. Q8 receives
a frontier entry and no baseline winner requires Q8 execution.

The [epoch study](knowledge_study.py) binds 40 source epochs and nine
training epochs. Its 7,716 detached certificates cover lookups, reader
proposals, verified actions, training stages and checkpoints. The
[query study](query_study.py) verifies the original envelopes inside
their leases, compares both executions, reruns the reader on program
handles and verifies the final delivery again. The timing sidecars
are excluded from deterministic evidence. The query timer covers
plan recheck, DER decoding, execution and the native bridge when used.
It excludes initial compilation, ingestion, source fetch, inference
and release. Alternate the first rail within each retrieval mode.

## Replay

Use a fresh output directory. The sibling Modular-AI checkout supplies
the pinned earlier studies and frozen reader. The archive records CPU
and package versions. Exact weight reproduction depends on the numerical
environment. Run the following from the BCIR repository root.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-v1
python3 "$U/verify_unicode.py" --group query-program
python3 "$U/verify_unicode.py" --group sinhala
python3 "$U/verify_unicode.py" --group sinhala-notices
python3 "$U/native_build.py" --profile "$P" --out build/sinhala-native
python3 "$U/verify_native.py" --built build/sinhala-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/sinhala-fits --sinhala
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-twenty --sinhala
python3 "$S/thaana_lexical.py" "$A" build/sinhala-lexical.json --sinhala
python3 "$S/knowledge_study.py" "$A" build/uc9-twenty build/sinhala-fits build/sinhala-epochs --sinhala --timings build/epoch-timings.json
python3 "$S/query_study.py" "$A" build/uc9-twenty build/sinhala-epochs build/queries.json --timings build/query-timings.json
diff -rq build/sinhala-epochs "$A/bcir-uc9-sinhala/epochs"
cmp build/queries.json "$A/bcir-uc9-sinhala/queries.json"
python3 "$A/bcir-uc9-sinhala/verify.py" --bcir . --replay build/uc9-twenty \
    --training build/sinhala-fits --lexical build/sinhala-lexical.json
```
