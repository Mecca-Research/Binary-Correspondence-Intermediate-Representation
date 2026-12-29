# UC-9 Bengali

The [Bengali profile](../../UNICODE_LANGREF.md#1410-uc-9-bengali) adds
all 96 assigned scalars in U+0980–U+09FF to the Unicode 17 catalog.
All eleven earlier profiles remain available. Latin stays the default.
This study trains nine small models on character pairs and separately
tests the existing reader on changing source documents.

## Unicode and database

| Measurement | Devanagari control | Bengali |
|---|---:|---:|
| Generation | `g-d7b86563b65f0362` | `g-cf3a5733856174bb` |
| Records | 5,435 | 5,531 |
| Blocks / parts | 46 / 62 | 47 / 63 |
| JSONL bytes | 5,132,799 | 5,218,674 |
| Manifest bytes | 132,889 | 134,792 |
| Joint statistics bytes | 72,545 | 73,504 |
| Populated / possible cells across 171 pairs | 4,109 / 12,935 | 4,189 / 13,224 |
| Locator bytes | 76,090 | 77,434 |
| DER bytes | 719,469 | 730,503 |
| Records per DER table | 4,096 + 1,339 | 4,096 + 1,435 |
| Remaining bytes under 1 MiB | 329,107 | 318,073 |

The [catalog checks](../unicode/repertoire_checks.py) compare the
earlier records by stable ID and rebuild the indexes, joint counts
and numeric order. Script Beng selects 96 records. The 32 unassigned
positions have no record. U+09E6–U+09EF encode decimal digits. The
six historical currency signs U+09F4–U+09F9 have exact numeric values
of 1/16, 1/8, 3/16, 1/4, 3/4 and 16. The native C and C++ checks
exercise the catalog and existing Unicode engines.

### Composition, provenance and segmentation

The [Bengali checks](../unicode/bengali_checks.py) cover three
composition exclusions. U+09DC, U+09DD and U+09DF expand into a
base and nukta under all four normalization forms. Each of the two
normalized scalars points to the same three source bytes. Conversely,
NFC combines U+09C7 with U+09BE to make O or U+09D7 to make AU.
The AU sign in `ক্ষৌ` retains both input ranges [9, 12) and [12, 15).
A 96-mark sequence exercises reordering by combining class.

All 37 consonants with the Unicode Indic_Conjunct_Break value
Consonant appear on both sides of U+09CD virama, including U+09F0
and U+09F1. The tests check word and grapheme endpoints at every
UTF-8 split on all 1,369 strings. Other cases cover stacked conjuncts,
spacing marks, the independent khanda ta and both joining controls.
Strict IDNA accepts the joiners after virama and rejects them in
invalid contexts. The identifier tests reject mixed scripts and digits.

## Direct SLM-7 training

The [pair sampler](prealign_data.py) uses NFC-stable letters,
nonspacing marks and lowercase Latin distractors in digest order.
The label asks whether the two characters share a script and broad
Unicode category. Each Bengali letter pairs with itself, a different
letter, a mark and a Latin distractor. The 80 training pairs use 20
letters, eight marks and 20 distractors. The 24 held-out pairs use
six other letters, two other marks and six other distractors.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 16 | 18 | 18 | 52 | 34 | 291 |
| Shuffled | 17 | 15 | 16 | 48 | 30 | 474 |
| Aligned | 21 | 22 | 19 | 62 | 44 | 705 |

Aligned features gave the highest total. All ten errors in that arm
came from pairs of different Bengali letters. It classified 8/18 of
those pairs correctly, compared with 10/18 with features off. It got
18/18 on each of identity, letter-mark and Latin distractor cases.
The aligned models can see the properties scored in field reconstruction.
The three seeds reuse the same 24 held-out pairs. These measurements
cannot establish language fluency.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2238 | 0.5037 | 0.4251 |
| Shuffled | 0.2943 | 0.5118 | 0.4589 |
| Aligned | 0.3184 | 0.4646 | 0.2963 |

The aligned arm gave the lowest secondary and tertiary collation
errors. Turning features off gave the lowest primary error.
Each width-32 model ran 64 full-batch AdamW steps. A step-32 resume
reproduced the remaining losses, gradient norms, final weights and
optimizer moments. Repeating the nine fits on the same host reproduced
the training files byte for byte. The 54 earlier fits from Hebrew
through Devanagari also reproduced. Retrieval examples stayed out of
training.

## Frozen reader

The [transfer runner](hebrew_arabic_transfer.py) compares the same
4→16→2 reader across twelve profiles, 15 panels and two source
revisions. The earlier profiles reproduce 91,080 archived outcomes.
The reader already used decoded UTF-8. Answers, rankings, scores and
cited spans stayed fixed as the catalog bindings changed.

Both fields are covered for 16/16 Bengali queries, up from 0/16 in
all preceding profiles. The vocabulary has 5,740 IDs. The median
of three warm opens was 26.54 ms. The Q15 query remains
`[-5525, -22283, 17325, 15700]`. The Beng filter returns ten results
on this catalog and zero on the earlier ones. The checks compare
the top ten with exhaustive scoring and replay the DER evidence.

| Bengali search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 30 | 15 | 15 | 23.62 |
| Bigram | 0 | 32 | 16 | 16 | 25.16 |
| Structured | 32 | 32 | 16 | 16 | 25.34 |
| Hybrid | 32 | 32 | 16 | 16 | 27.51 |

A change counts only when both revisions produce the right answer.
The reader proposes an answer at the original 0.5 threshold. Before
releasing a citation the selector requires the exact subject and
relation among the candidates and checks the source bytes.

### Lexical tie

Lexical search discards field order and can map different subjects
to the same term bucket. In zero-based case 4, the query `পড়া০৪ শহর`
matches four tied rows in both revisions. Rows 6, 8 and 21 come before
the correct row 23. At the original cutoff of three the reader and
selector abstain. The [depth diagnostic](thaana_lexical.py) repeats
the same cases on Latin and Bengali. Both catalogs tracked 15/16
changes at three candidates and 16/16 at four and eight candidates.
These 192 extra probes count separately. The cutoff would need
independent examples for tuning.

### Notices and access

The [constructed Bengali notices](../unicode/bengali_notices.py)
supply two revisions of a file, download and link. A request for
`নৌকা` must cite the source spelling `নৌকা`. Other checks cover
missing nukta, O in place of AU, a lookalike flight code, literal
digits, route qualifiers and quoted word order. U+09FD separates
words inside a sentence. The shared dandas end sentences.

Each provider ranked 14/16 supported passages first, cited 16/16,
clarified 4/4 ambiguities, withheld 10/10 unsupported answers and
tracked all four changes. The earlier technical hybrid control cited
9/12 within the first three results.

Each profile contributes 5,760 transfer decisions, 1,200 transfer
denials, 299 original passage outcomes and ten sets of 165 notice
outcomes. The 106,908 total includes the 91,080 prior outcomes.
All 24,540 denied requests withheld both text and citations.
The checks cover missing grants, stale revisions and revocations.
These constructed cases do not measure general retrieval quality.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-v1
python3 "$U/verify_unicode.py" --group bengali
python3 "$U/verify_unicode.py" --group bengali-notices
python3 "$U/native_build.py" --profile "$P" --out build/bengali-native
python3 "$U/verify_native.py" --built build/bengali-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/bengali-fits --bengali
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-twelve --bengali
python3 "$S/thaana_lexical.py" "$A" build/bengali-lexical.json --bengali
python3 "$A/bcir-uc9-bengali/verify.py" --bcir . --replay build/uc9-twelve \
    --training build/bengali-fits --lexical build/bengali-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next is UC-9 Gurmukhi.** Retain all twelve profiles. Check nukta
exclusions, addak, vowel signs, virama boundaries and original byte
spans. There are 2,661 record slots and 318,073 DER bytes left.
