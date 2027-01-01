# UC-9 Tamil

The [Tamil profile](../../UNICODE_LANGREF.md#1414-uc-9-tamil) adds all
72 assigned characters in U+0B80–U+0BFF. The 51 Tamil Supplement
characters stay outside this block study. Latin remains the default.
We trained nine small models on character pairs. A separate experiment
ran the frozen retrieval reader against all sixteen catalog profiles.

## Catalog and Unicode behavior

| Measurement | Odia control | Tamil |
|---|---:|---:|
| Generation | `g-14e09a7a713b5634` | `g-c3538254d9484134` |
| Records | 5,793 | 5,865 |
| Blocks / parts | 50 / 66 | 51 / 67 |
| JSONL bytes | 5,453,451 | 5,517,140 |
| Manifest bytes | 140,128 | 141,878 |
| Joint statistics bytes | 76,024 | 76,834 |
| Populated / possible cells across 171 pairs | 4,390 / 14,103 | 4,458 / 14,400 |
| Locator bytes | 81,102 | 82,110 |
| DER bytes | 760,108 | 768,134 |
| Records per DER table | 4,096 + 1,697 | 4,096 + 1,769 |
| Remaining bytes under 1 MiB | 288,468 | 280,442 |

The [catalog checks](../unicode/repertoire_checks.py) compare the
earlier records by stable ID. The `Taml` filter selects 37 letters,
14 marks, ten decimal digits, three other numbers, seven symbols
and one currency sign. U+0BF0–U+0BF2 have values 10, 100 and 1,000.
U+0BF9 denotes the rupee. The native C and C++ checks exercise the
catalog and Unicode engines.

### Independent AU, vowel signs and pulli

The [script checks](../unicode/tamil_checks.py) exercise all four
normalization forms with and without Quick_Check. NFC and NFKC
compose `ஔ` to independent `ஔ`. Vowel signs O, OO and AU also have
two-part spellings. The OO in `கோ` occupies both [3, 6) and [6, 9).
In `கோ` it occupies [3, 6). Both spellings encode as `xn--clc2i`
under strict IDNA. The vowel checks cover every UTF-8 split for
both spellings of independent AU and for each sign after each letter.

Tamil pulli has Indic_Conjunct_Break Extend. In `க்ஷ` the first
grapheme ends after pulli, at byte six. The two graphemes form one
word. The tests exercise all 1,369 ordered letter pairs at ten UTF-8
splits each. ZWJ and ZWNJ after pulli stay with the first grapheme.
Other checks cover identifier restrictions, digit lookalikes, IDNA
joiner contexts, collation, bidirectional display and page boundaries.

## Direct SLM-7 training

Tamil has three nonspacing marks (Mn). The [sampler](prealign_data.py)
needs ten distinct marks. For Tamil alone it pools all three Mn and
eleven spacing marks (Mc) before sorting by SHA-256 of the UTF-8 bytes.
The first eight marks go to training, the next two to evaluation.
The held-out marks are U+0BC7 (Mc) and U+0B82 (Mn). The independent
archive verifier rebuilds this ordering from code points.

Training uses 20 letters, eight marks and 20 Latin distractors.
Evaluation uses six other letters, two marks and six distractors.
Each base pairs with itself, another letter, a mark and a distractor.
The task predicts agreement in script and broad category. The 80
training and 24 held-out pairs share no scalar IDs.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 14 | 17 | 16 | 47 | 29 | 249 |
| Shuffled | 16 | 18 | 15 | 49 | 31 | 480 |
| Aligned | 24 | 21 | 21 | 66 | 48 | 714 |

Aligned features improved accuracy by 26.4 percentage points over
features off. They scored 18/18 on identical pairs, 15/18 on other
letters, 15/18 on marks and 18/18 on Latin distractors. The aligned
arm sees the properties it reconstructs. All seeds repeat the same
24 examples. This experiment cannot establish Tamil fluency.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2225 | 0.4940 | 0.3915 |
| Shuffled | 0.3017 | 0.4853 | 0.4272 |
| Aligned | 0.3436 | 0.4329 | 0.3198 |

Features off gave the lowest primary collation error. Aligned features
gave the lowest secondary and tertiary errors. Each width-32 model
ran 64 full-batch AdamW steps. Resuming at step 32 reproduced losses,
gradient norms, weights and optimizer moments. Repeating the nine
fits and the 90 earlier fits reproduced the recorded files.

## Frozen reader and citations

The [transfer runner](hebrew_arabic_transfer.py) keeps the 4→16→2
reader fixed across 19 panels, two revisions and 16 profiles. Both
fields have full scalar coverage on 16/16 Tamil queries here and
0/16 on earlier profiles. The reader already used decoded UTF-8.
Rankings, scores, proposals and cited spans stayed fixed. There are
6,082 token IDs. The median of three warm opens was 32.63 ms.

With Q15 query `[-5525, -22283, 17325, 15700]` the `Taml` filter
returns ten digits here and zero rows on earlier profiles. The tests
check exhaustive ranking and replay the DER evidence.

| Tamil search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 30 | 15 | 15 | 21.64 |
| Bigram | 0 | 32 | 16 | 16 | 25.87 |
| Structured | 32 | 32 | 16 | 16 | 24.30 |
| Hybrid | 32 | 32 | 16 | 16 | 26.64 |

A change counts only when both revisions give the correct answer.
The reader proposes an answer at 0.5. The selector independently
checks subject, relation and original evidence before release.

The lexical buckets for `கொடி௦௩` and `நகரம்` tied rows 0, 2, 3
and 5. The correct row came fourth, so both revisions produced an
abstention at depth three. The [depth probes](thaana_lexical.py)
recovered it at four and eight on both Latin and Tamil. These 192
probes are separate from the fixed top-three comparison.

### Sensitivity to district labels

The archive verifier recomputes 128 single-candidate controls from
the frozen weights. The reader accepted all 32 exact rows and
rejected all 96 negative controls. The [Gujarati](UC9_GUJARATI.md)
overlap experiment with Tamil consonants gave 320 more scores.
Exact matches fell below threshold when two or more boundary-marked
bigrams were shared. At zero overlap the wrong relation passed too.

A separate set of eight Tamil place names tests whether adding
`மாவட்டம்` (district) to both subjects affects an otherwise exact
match. For each of two relations the test also changes the subject,
changes the relation or reverses the fields, giving 128 scores.

| Relation | Subject | Exact accepted / 8 | Wrong relation accepted / 8 | Other negatives accepted / 16 |
|---|---|---:|---:|---:|
| மாவட்ட ஆட்சியர் | Name | 7 | 2 | 0 |
| மாவட்ட ஆட்சியர் | Name + மாவட்டம் | 0 | 0 | 0 |
| தலைமை இடம் | Name | 7 | 0 | 0 |
| தலைமை இடம் | Name + மாவட்டம் | 4 | 0 | 0 |

The reader accepted `துணை மாவட்ட ஆட்சியர்` twice for `மாவட்ட ஆட்சியர்`.
Adding the suffix reduced exact acceptances from 14/16 to 4/16.
These authored examples measure the reader in isolation. They do
not estimate a production error rate. The cutoff, evidence checks
and reader remain unchanged in the primary experiment.

### Tamil notices and denials

The [notices](../unicode/tamil_notices.py) use a file, a download and
a link, each in two revisions. `ஔவை` and `கோவை` retrieve the original
spellings `ஔவை` and `கோவை`. Dropping pulli, replacing OO with O,
substituting ASCII digits or using Cyrillic ES in BC17 requires
abstention. Qualifiers and quoted order resolve ambiguous routes
and teams.

Each provider ranked 14/16 supported passages first, cited 16/16,
clarified 4/4 ambiguities, withheld 10/10 unsupported answers and
tracked four changes. The earlier technical hybrid control cited
9/12 within three candidates.

Each profile contributes 7,296 transfer decisions, 1,520 transfer
denials, 299 original passage outcomes and fourteen sets of 165
notice outcomes. The 182,800 total includes all 161,940 earlier
outcomes. All 42,640 denied requests withheld text and citations.
The checks cover missing grants, stale revisions and revocations.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-v1
python3 "$U/verify_unicode.py" --group tamil
python3 "$U/verify_unicode.py" --group tamil-notices
python3 "$U/native_build.py" --profile "$P" --out build/tamil-native
python3 "$U/verify_native.py" --built build/tamil-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/tamil-fits --tamil
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-sixteen --tamil
python3 "$S/thaana_lexical.py" "$A" build/tamil-lexical.json --tamil
python3 "$A/bcir-uc9-tamil/verify.py" --bcir . --replay build/uc9-sixteen \
    --training build/tamil-fits --lexical build/tamil-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next build — UC-9 Telugu.** Keep all sixteen controls and the frozen
reader. Test AI composition, virama, digits, fractions and citation bytes.
