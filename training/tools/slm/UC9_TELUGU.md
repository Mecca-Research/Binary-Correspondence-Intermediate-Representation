# UC-9 Telugu

The [Telugu profile](../../UNICODE_LANGREF.md#1415-uc-9-telugu) adds all
101 assigned characters in U+0C00–U+0C7F. These cover the full Unicode
17 `Telu` script. Latin is still the default. We trained nine models
on character pairs and separately ran the frozen retrieval reader
against all seventeen catalog profiles.

## Catalog and Unicode behavior

| Measurement | Tamil control | Telugu |
|---|---:|---:|
| Generation | `g-c3538254d9484134` | `g-2a6dad3b16be859b` |
| Records | 5,865 | 5,966 |
| Blocks / parts | 51 / 67 | 52 / 68 |
| JSONL bytes | 5,517,140 | 5,607,438 |
| Manifest bytes | 141,878 | 144,036 |
| Joint statistics bytes | 76,834 | 78,033 |
| Populated / possible cells across 171 pairs | 4,458 / 14,400 | 4,550 / 14,860 |
| Locator bytes | 82,110 | 83,524 |
| DER bytes | 768,134 | 779,768 |
| Records per DER table | 4,096 + 1,769 | 4,096 + 1,870 |
| Remaining bytes under 1 MiB | 280,442 | 268,808 |

The [catalog checks](../unicode/repertoire_checks.py) compare earlier
records by stable ID. The Telugu block contains 58 letters, 17
nonspacing and seven spacing marks, ten decimal digits, seven fraction
digits, the Siddham punctuation mark and the Tuumu symbol. The
fraction digits store coefficients for odd or even powers of four.
For example, U+0C79 and U+0C7C both store 1/1 and remain distinct
search terms. Native C and C++ checks exercise the catalog and engines.

U+0C5C TELUGU ARCHAIC SHRII entered Unicode 17. The record comes from
the pinned data even on older hosts. Its strict IDNA encoding is
`xn--0qc`. The identifier policy refuses it. The differential accounts
for the assignment when checking how many records a host can compare.

### AI composition across an intervening mark

The [script tests](../unicode/telugu_checks.py) exercise all four forms
with and without Quick_Check. NFC and NFKC compose U+0C46 E and U+0C56
AI LENGTH MARK to U+0C48 AI. Both `కై` and `కై` encode as `xn--zoc6h`.
The composed sign in the second spelling retains [3, 6) and [6, 9).

Insert U+0C55 LENGTH MARK between E and AI LENGTH MARK. Its combining
class 84 leaves the class-91 mark free to compose with E. The AI sign
now points to [3, 6) and [9, 12). A single bounding range would
incorrectly attribute the intervening mark's bytes to AI. A separate
case reverses four marks and checks the original byte positions
after sorting by combining class.

### Conjuncts

Telugu virama U+0C4D has Indic_Conjunct_Break Linker. Each ordered
pair of the 39 consonants around virama forms one grapheme and one
word at all ten UTF-8 splits. That gives 15,210 split checks for
1,521 sequences. After virama, ZWJ preserves the conjunct and ZWNJ
introduces a break before the next consonant. Both AI spellings
after each consonant and `క్ష` add 692 grapheme split checks.

## Direct SLM-7 training

The [sampler](prealign_data.py) keeps the original digest ordering of
NFC-stable letters and nonspacing marks. Telugu supplies 17 eligible
marks. Training uses 20 letters, eight marks and 20 Latin distractors.
Evaluation uses six other letters, two marks (U+0C4A and U+0C46) and
six distractors. The 80 training pairs and 24 held-out pairs share
no scalar IDs. A pair tests agreement in script and broad category.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 15 | 13 | 19 | 47 | 29 | 272 |
| Shuffled | 18 | 19 | 17 | 54 | 36 | 475 |
| Aligned | 24 | 21 | 22 | 67 | 49 | 718 |

Aligned features improved accuracy by 27.8 percentage points over
features off. They scored 18/18 on identical pairs, 16/18 on other
letters, 15/18 on marks and 18/18 on Latin distractors. The aligned
arm sees the properties it reconstructs. The three seeds repeat the
same 24 examples. This experiment cannot establish Telugu fluency.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.1695 | 0.5526 | 0.4567 |
| Shuffled | 0.3401 | 0.4621 | 0.4081 |
| Aligned | 0.2749 | 0.3007 | 0.2650 |

Features off gave the lowest primary collation error. Aligned features
gave the lowest secondary and tertiary errors. Each width-32 model
ran 64 full-batch AdamW steps. Resuming at step 32 reproduced losses,
gradient norms, weights and optimizer moments. The nine Telugu fits
and all 99 earlier fits reproduced their recorded files.

## Frozen reader and citations

The [transfer runner](hebrew_arabic_transfer.py) keeps the original
4→16→2 reader fixed across 20 panels, two revisions and 17 profiles.
Full scalar coverage of both fields rose from 0/16 to 16/16 Telugu
queries. The reader already used decoded UTF-8. Rankings, scores,
proposals and cited spans stayed fixed. The vocabulary has 6,185
IDs. The median of three warm opens was 28.67 ms.

The Q15 query `[-5525, -22283, 17325, 15700]` with the `Telu` filter
returns the ten decimal digits here and no rows on earlier profiles.
The tests check exhaustive ranking and replay the DER evidence.

| Telugu search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 32 | 16 | 16 | 22.51 |
| Bigram | 0 | 32 | 16 | 16 | 25.52 |
| Structured | 32 | 32 | 16 | 16 | 24.55 |
| Hybrid | 32 | 32 | 16 | 16 | 24.30 |

A change requires a correct answer on both revisions. The reader
proposes an answer at 0.5. The selector independently checks the
subject, relation and source bytes. Lexical and bigram retrieval
put the right evidence second on every Telugu case. Structured and
hybrid retrieval put it first. The separate [lexical probes](thaana_lexical.py)
on Latin and Telugu verified all 192 answers at depths three, four
and eight. The primary comparison uses three candidates.

### Reader behavior on overlapping labels

The archive verifier recomputes 128 single-candidate controls. The
reader accepted all 32 exact rows and rejected 96 negatives. In
the [Gujarati](UC9_GUJARATI.md) overlap experiment repeated with
Telugu consonants, 320 scores cover 20 feature patterns. Two or more
shared boundary-marked bigrams caused exact matches to fall below
threshold. At zero overlap the wrong relation also passed.

Eight additional Telugu place names test the effect of adding
`జిల్లా` (district) to both subjects. Each query is paired with
the exact row, a changed place, a changed relation and a reversal.
The two relations and two suffix conditions give 128 scores.

| Relation | Subject | Exact accepted / 8 | Wrong relation accepted / 8 | Other negatives accepted / 16 |
|---|---|---:|---:|---:|
| జిల్లా కలెక్టర్ | Name | 8 | 4 | 0 |
| జిల్లా కలెక్టర్ | Name + జిల్లా | 0 | 0 | 0 |
| ప్రధాన కేంద్రం | Name | 8 | 0 | 0 |
| ప్రధాన కేంద్రం | Name + జిల్లా | 8 | 0 | 0 |

With bare names the reader accepted `అదనపు జిల్లా కలెక్టర్` four
times for `జిల్లా కలెక్టర్`. Appending the suffix eliminated all
eight correct matches for that relation. It preserved all eight
for `ప్రధాన కేంద్రం`. These authored probes isolate the reader.
They cannot estimate production error rates. The primary study
retains the cutoff and independent evidence checks.

### Telugu notices and denials

The [notices](../unicode/telugu_notices.py) use a file, a download
and a link in two revisions. Queries for `చైత్ర` and `మైత్రి` cite
`చైత్ర` and `మైత్రి` in the original bytes. Omitting virama,
replacing AI with E, using ASCII digits or substituting Cyrillic ES
in BC17 requires abstention. Qualifiers and quoted word order
resolve otherwise ambiguous routes and teams.

Each provider ranked 14/16 supported passages first, cited 16/16,
clarified 4/4 ambiguities, withheld 10/10 unsupported answers and
tracked four changes. The earlier technical hybrid control cited
9/12 within three candidates.

Each profile contributes 7,680 transfer decisions, 1,600 transfer
denials, 299 original passage outcomes and fifteen sets of 165
notice outcomes. The 204,918 total includes all 182,800 prior
outcomes. All 47,940 denied requests withheld text and citations.
The tests cover missing grants, stale revisions and revocations.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-v1
python3 "$U/verify_unicode.py" --group telugu
python3 "$U/verify_unicode.py" --group telugu-notices
python3 "$U/native_build.py" --profile "$P" --out build/telugu-native
python3 "$U/verify_native.py" --built build/telugu-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/telugu-fits --telugu
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-seventeen --telugu
python3 "$S/thaana_lexical.py" "$A" build/telugu-lexical.json --telugu
python3 "$A/bcir-uc9-telugu/verify.py" --bcir . --replay build/uc9-seventeen \
    --training build/telugu-fits --lexical build/telugu-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next build — UC-9 Kannada.** Preserve all seventeen controls. Test
recursive vowel composition and specify a disjoint sample from the
eight nonspacing and fifteen spacing marks before training.
