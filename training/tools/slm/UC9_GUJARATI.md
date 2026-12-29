# UC-9 Gujarati

The [Gujarati profile](../../UNICODE_LANGREF.md#1412-uc-9-gujarati)
adds all 91 assigned characters in U+0A80–U+0AFF to the Unicode 17
catalog. Latin remains the default. Thirteen earlier profiles serve as
controls. The retrieval study keeps the reader fixed. A separate
SLM-7 experiment trains nine models on character pairs.

## Catalog and Unicode behavior

| Measurement | Gurmukhi control | Gujarati |
|---|---:|---:|
| Generation | `g-6a211f73bf90c6f2` | `g-e9bf337888172a18` |
| Records | 5,611 | 5,702 |
| Blocks / parts | 48 / 64 | 49 / 65 |
| JSONL bytes | 5,290,661 | 5,372,512 |
| Manifest bytes | 136,563 | 138,387 |
| Joint statistics bytes | 74,335 | 75,218 |
| Populated / possible cells across 171 pairs | 4,253 / 13,515 | 4,321 / 13,808 |
| Locator bytes | 78,554 | 79,828 |
| DER bytes | 739,592 | 749,920 |
| Records per DER table | 4,096 + 1,515 | 4,096 + 1,606 |
| Remaining bytes under 1 MiB | 308,984 | 298,656 |

The [catalog checks](../unicode/repertoire_checks.py) compare prior
records by stable ID and reconstruct the index counts, numeric order
and joint statistics. Filtering by Gujr gives 53 letters, 19 nonspacing
marks, seven spacing marks, ten decimal digits, one abbreviation sign
and one currency symbol. The 37 unassigned positions have no records.
The native C and C++ checks cover the catalog and Unicode engines.

### Conjuncts and byte spans

The [script checks](../unicode/gujarati_checks.py) enumerate all 35
Indic_Conjunct_Break consonants, including U+0AF9 ZHA. U+0ACD virama
is a Linker. All 1,225 pairs with virama between them form one grapheme
and one word at all ten UTF-8 splits. ZWJ after virama keeps `ક્ષ`
together. ZWNJ introduces a break before SSA. Fifteen vowel signs
each follow KA and the conjunct KSHA at all byte splits, giving
300 more checks. The sign I in `ક્ષિ` occupies bytes [9, 12).

All four normalization forms preserve each assigned scalar on its
own. For KA, VIRAMA, NUKTA, SSA the engine moves nukta (class 7)
ahead of virama (class 9). The four original spans in output order
are [0, 3), [6, 9), [3, 6) and [9, 12). Runs of 64 marks on either
side of a class-zero sign test that reordering stops at that sign.
ZHA stays distinct from JA plus nukta. The vowel spellings `કૉ`,
`કો` and `કેા` remain distinct. The checks also cover identifier
restrictions, confusable digits, strict IDNA and joining contexts.

## Direct SLM-7 training

The [pair sampler](prealign_data.py) orders eligible letters, marks
and Latin distractors by digest. Training uses 20 Gujarati letters,
eight marks and 20 Latin distractors. Evaluation uses six other
letters, two other marks and six other distractors. Pairing each
letter with itself, another letter, a mark and a Latin distractor
gives 80 training and 24 held-out pairs. The label tests agreement
in script and broad Unicode category.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 17 | 16 | 14 | 47 | 29 | 307 |
| Shuffled | 15 | 14 | 17 | 46 | 28 | 519 |
| Aligned | 18 | 18 | 22 | 58 | 40 | 712 |

Aligned features improved the total by 15.3 percentage points over
features off. They scored 18/18 on identical pairs, 13/18 on other
letters, 9/18 on letter-mark pairs and 18/18 on Latin distractors.
The mark result fell from 12/18 with features off. The aligned arm
sees the properties it reconstructs. Each seed repeats the same
24 examples. The test measures character properties and cannot
establish Gujarati fluency.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2162 | 0.5440 | 0.4237 |
| Shuffled | 0.2756 | 0.4560 | 0.3734 |
| Aligned | 0.2550 | 0.3198 | 0.3501 |

Features off gave the lowest primary collation error. Aligned
features gave the lowest secondary and tertiary errors. Each width-32
model ran 64 full-batch AdamW steps. Resuming at step 32 reproduced
losses, gradient norms, weights and optimizer moments. Repeating
the nine fits and 72 earlier fits from Hebrew through Gurmukhi on
this host reproduced every training file byte for byte. Training
used no retrieval examples.

## Frozen reader and citations

The [transfer runner](hebrew_arabic_transfer.py) uses the original
4→16→2 reader on 17 panels and two revisions. It already operated on
decoded UTF-8. New profile bindings preserved ranks, scores, proposed
answers and citation spans. Full scalar coverage of both fields grew
from 0/16 to 16/16 Gujarati queries. The vocabulary has 5,915 IDs.
The median of three warm opens was 32.78 ms. With the fixed Q15 query
`[-5525, -22283, 17325, 15700]` the Gujr filter returns the ten digits
on this catalog and zero results on each earlier one. The checks
compare against exhaustive scoring and replay the DER evidence.

| Gujarati search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 28 | 14 | 14 | 24.63 |
| Bigram | 0 | 32 | 16 | 16 | 27.86 |
| Structured | 32 | 32 | 16 | 16 | 25.16 |
| Hybrid | 32 | 32 | 16 | 16 | 27.76 |

A change counts only when both revisions give the right answer.
The reader proposes an answer at 0.5. The independent selector
requires matching subject and relation among admitted candidates
and checks the original bytes before releasing a citation.

### Why lexical search missed two changes

For `સુરત૦૧` and `શાળા૦૭` with relation `શહેર`, each lexical
bucket pair matches four rows. In both revisions the target was
fourth in capture order, outside the first three. Search returned
no answer for those cases. On the Latin and Gujarati profiles the
[depth diagnostic](thaana_lexical.py) recovered both targets at
four and eight candidates. The 192 depth probes count separately.
The primary comparison still uses three candidates.

### Sensitivity to shared bigrams

The Modular-AI verifier recomputes 128 single-candidate scores from
the original reader weights and captured fields. At the original
threshold the reader accepted all 32 exact rows and rejected 96
reversed, shuffled or wrong-relation rows. Setting either or both
cross-field similarities to zero left those decisions unchanged.

The [Gurmukhi study](UC9_GURMUKHI.md) found abstentions when the
subject and relation shared bigrams. A separate controlled test
varies that overlap while fixing field lengths and aligned scores.
Two five-letter strings each have six boundary-marked bigrams.
Sharing the first or last `k` gives a Jaccard similarity of
`k / (12 - k)`. Each level uses eight rotations in both directions.
For a near miss, replacing the outside letter away from the shared
end reduces one aligned similarity from 1 to 0.5.

| Shared bigrams | Exact score | Exact accepted / 16 | Wrong subject accepted / 16 | Wrong relation accepted / 16 | Reversed accepted / 16 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.997389 | 16 | 0 | 16 | 0 |
| 1 | 0.875237 | 16 | 0 | 0 | 0 |
| 2 | 0.038586 | 0 | 0 | 0 | 0 |
| 3 | 0.000048 | 0 | 0 | 0 | 0 |
| 4 | <0.000001 | 0 | 0 | 0 | 0 |

At zero overlap the wrong-relation score reaches 0.547523.
At two or more shared bigrams the exact score falls below threshold.
These 320 synthetic scores repeat 20 input patterns. They illustrate
reader behavior in isolation, with no source release. They cannot
estimate error rates on natural queries. The original weights,
threshold and independent verification remain unchanged.

### Gujarati notices and denials

The [constructed notices](../unicode/gujarati_notices.py) use two
revisions of a file, a download and a link. A train query puts nukta
before virama while the cited code retains their original order.
Removing nukta, changing candra O to O, replacing Gujarati digits
with ASCII digits or using a Cyrillic lookalike in BC17 requires
abstention. Qualifiers and quoted word order resolve ambiguous routes
and teams. U+0AF0 separates terms within a sentence.

Lexical search ranked 12/16 supported passages first. Bigram and
hybrid search each ranked 14/16 first. Each provider cited 16/16,
clarified 4/4 ambiguities, withheld 10/10 unsupported answers and
tracked all four changes. The earlier technical hybrid control
cited 9/12 within three candidates. These constructed examples
cannot establish general retrieval quality.

Each profile contributes 6,528 transfer decisions, 1,360 transfer
denials, 299 original passage outcomes and twelve sets of 165 notice
outcomes. The 142,338 total includes all 123,994 prior outcomes.
All 32,970 denied requests withheld text and citations. The checks
cover missing grants, stale revisions and revocations.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-v1
python3 "$U/verify_unicode.py" --group gujarati
python3 "$U/verify_unicode.py" --group gujarati-notices
python3 "$U/native_build.py" --profile "$P" --out build/gujarati-native
python3 "$U/verify_native.py" --built build/gujarati-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/gujarati-fits --gujarati
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-fourteen --gujarati
python3 "$S/thaana_lexical.py" "$A" build/gujarati-lexical.json --gujarati
python3 "$A/bcir-uc9-gujarati/verify.py" --bcir . --replay build/uc9-fourteen \
    --training build/gujarati-fits --lexical build/gujarati-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next is UC-9 Odia.** Keep all fourteen controls. Check two-part
vowels, nukta exclusions, conjuncts, digits and original source
spans in the Oriya block. The two DER tables have 2,490 slots and
298,656 bytes left.
