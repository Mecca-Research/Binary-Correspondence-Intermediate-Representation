# UC-9 Kannada

Adding Kannada brings the Unicode 17 catalog to 6,058 records. The
[Telugu](UC9_TELUGU.md) catalog and the sixteen earlier profiles serve
as controls. The new scalar features improved pair classification in
the direct fits. The frozen reader still missed one change when a
four-way lexical tie put the evidence outside its three candidates.

## Catalog and Unicode behavior

| Measurement | Telugu control | Kannada |
|---|---:|---:|
| Generation | `g-2a6dad3b16be859b` | `g-41ba48395f3e7523` |
| Records | 5,966 | 6,058 |
| Blocks / parts | 52 / 68 | 53 / 69 |
| JSONL bytes | 5,607,438 | 5,690,096 |
| Manifest bytes | 144,036 | 145,872 |
| Joint statistics bytes | 78,033 | 78,929 |
| Populated / possible cells across 171 pairs | 4,550 / 14,860 | 4,621 / 15,163 |
| Locator bytes | 83,524 | 84,812 |
| DER bytes | 779,768 | 790,210 |
| Records per DER table | 4,096 + 1,870 | 4,096 + 1,962 |
| Remaining bytes under 1 MiB | 268,808 | 258,366 |

The [catalog checks](../unicode/kannada_checks.py) compare the
`kannada` block with `script=Knda`. The 92 records comprise 58 letters,
eight nonspacing marks, fifteen spacing marks, ten decimal digits and
one punctuation character. The host comparison accounts for U+0CF3
(Unicode 15) and U+0CDC KANNADA ARCHAIC SHRII (17). The pinned data
supplies both regardless of the host version. The native build uses
the same generation and record digests.

### Three spellings of OO

| Vowel sign | Scalar | Direct decomposition | Fully decomposed |
|---|---|---|---|
| II | 0CC0 | 0CBF 0CD5 | 0CBF 0CD5 |
| EE | 0CC7 | 0CC6 0CD5 | 0CC6 0CD5 |
| AI | 0CC8 | 0CC6 0CD6 | 0CC6 0CD6 |
| O | 0CCA | 0CC6 0CC2 | 0CC6 0CC2 |
| OO | 0CCB | 0CCA 0CD5 | 0CC6 0CC2 0CD5 |

In `ಕೋ`, E and UU compose to O, then O and the length mark
compose to OO. The output vowel retains [3, 6), [6, 9) and [9, 12)
in the source. The shorter `ಕೋ` and `ಕೋ` contribute two ranges and
one respectively. All three map to `xn--nsc2i` under strict IDNA.
Swapping the last two components produces EE followed by UU.
The tests run all four normalization forms with and without quick
checks and exercise 5,684 UTF-8 splits across the 58 letters and
eleven spellings. Reordering nukta and virama also preserves the
original ranges.

### Virama boundaries

Unicode 17 assigns Indic_Conjunct_Break Extend to U+0CCD. All
3,364 ordered letter pairs with intervening virama form two extended
grapheme clusters within one word, at all ten byte splits. For
example, `ಕ್ಷಿ` breaks after virama. Inserting ZWJ or ZWNJ moves the
break after the joiner. These are default text boundaries. Rendering
a conjunct is a separate question.

## Direct SLM-7 training

The [sampler](prealign_data.py) orders NFC-stable scalars by the
SHA-256 digest of their UTF-8 encoding. Kannada has only eight Mn
marks, so it follows the Tamil rule and orders Mn and Mc together.
Training uses 20 letters, eight marks and 20 Latin distractors.
Evaluation uses six other letters, U+0CC3 and U+0CD5, and six
other distractors. The 80 training and 24 evaluation pairs share
no scalar IDs. The task tests agreement in script and broad category.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 15 | 15 | 17 | 47 | 29 | 243 |
| Shuffled | 16 | 16 | 17 | 49 | 31 | 490 |
| Aligned | 22 | 24 | 22 | 68 | 50 | 718 |

The four aligned errors were on pairs of different Kannada letters.
The aligned models got all 18 identity, 18 mark and 18 Latin cases
right. Aligned input includes the properties reconstructed by the
field head. Each seed repeats the same 24 examples. The results
measure character properties and cannot establish Kannada fluency.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2192 | 0.4235 | 0.3745 |
| Shuffled | 0.2911 | 0.4314 | 0.3559 |
| Aligned | 0.2712 | 0.3261 | 0.3712 |

Each arm had the lowest mean absolute error on one collation level.
The width-32 models ran 64 full-batch AdamW steps. Resuming at step
32 reproduced losses, gradient norms, weights and optimizer moments.
The nine Kannada fits and 108 earlier fits reproduced their files.

## Frozen reader and citations

The [transfer runner](hebrew_arabic_transfer.py) uses the same
4→16→2 reader across 21 panels, two revisions and 18 profiles.
Full scalar coverage of both Kannada fields rose from 0/16 to 16/16.
The reader already works with decoded UTF-8. Ranks, predictions and
citations stayed fixed across profiles. The vocabulary has 6,279
IDs. The median of three warm opens was 34.34 ms.

With `script=Knda`, the Q15 query `[-5525, -22283, 17325, 15700]`
returns U+0CE6 through U+0CEF in order on the new profile and no
matches on the controls. The projection checks use exhaustive
ranking and replay the DER evidence.

| Kannada search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 30 | 15 | 15 | 20.81 |
| Bigram | 0 | 32 | 16 | 16 | 22.69 |
| Structured | 32 | 32 | 16 | 16 | 22.19 |
| Hybrid | 32 | 32 | 16 | 16 | 24.07 |

Lexical case 11 asks for `ಕೋಣೆ೧೧` and `ನಗರ`. Rows 9, 11, 42 and
44 share the same pair of hash buckets. The exact target is row 44.
Both revisions abstained at depth three. A separate [depth probe](thaana_lexical.py)
on the first and last profiles recovered 32/32 at depths four and
eight, with identical ranking prefixes. The primary run stays at three.

### Reader limits

The independent verifier rescored the frozen reader on 128 individual
candidates. All 32 exact rows passed and all 96 negatives failed.
In 320 synthetic Kannada controls at five levels of overlap, exact
matches passed with zero or one shared boundary-marked bigram. At
two or more they all failed. At zero, all 16 wrong relations passed.

Eight additional place names test the effect of adding `ಜಿಲ್ಲೆ`
(district) to subjects. The two relation pairs, two suffix conditions
and four candidate types give 128 authored scores.

| Relation | Subject | Exact accepted / 8 | Wrong relation accepted / 8 | Other negatives accepted / 16 |
|---|---|---:|---:|---:|
| ಜಿಲ್ಲಾಧಿಕಾರಿ | Name | 7 | 7 | 0 |
| ಜಿಲ್ಲಾಧಿಕಾರಿ | Name + ಜಿಲ್ಲೆ | 0 | 0 | 0 |
| ಪ್ರಧಾನ ಕೇಂದ್ರ | Name | 8 | 0 | 0 |
| ಪ್ರಧಾನ ಕೇಂದ್ರ | Name + ಜಿಲ್ಲೆ | 8 | 0 | 0 |

For `ಜಿಲ್ಲಾಧಿಕಾರಿ`, the reader accepted `ಅಪರ ಜಿಲ್ಲಾಧಿಕಾರಿ` for
seven names. Adding the district suffix suppressed all eight exact
matches. These probes score one candidate at a time. The retrieval
system checks the requested fields and evidence before any release.

### Notices and denials

The [notices](../unicode/kannada_notices.py) use a file, a download
and a link across two revisions. Queries for `ಕೋಲಾರ` and `ಮೈಸೂರು`
cite the original `ಕೋಲಾರ` and `ಮೈಸೂರು` bytes. Omitting virama,
substituting O for OO, changing Kannada digits to ASCII or replacing
C in BC17 with Cyrillic ES requires abstention. Qualifiers and quoted
word order disambiguate routes and teams.

Each provider ranked 14/16 supported passages first, cited 16/16,
clarified 4/4 ambiguities, withheld 10/10 unsupported answers and
tracked four changes. The technical hybrid control cited 9/12 within
three candidates.

Each profile contributes 8,064 transfer decisions, 1,680 transfer
denials, 299 original passage outcomes and sixteen sets of 165 notice
outcomes. The 228,294 total includes 204,918 historical controls.
All 53,550 denied requests withheld text and citations. The checks
cover missing grants, stale revisions and revocations.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-v1
python3 "$U/verify_unicode.py" --group kannada
python3 "$U/verify_unicode.py" --group kannada-notices
python3 "$U/native_build.py" --profile "$P" --out build/kannada-native
python3 "$U/verify_native.py" --built build/kannada-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/kannada-fits --kannada
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-eighteen --kannada
python3 "$S/thaana_lexical.py" "$A" build/kannada-lexical.json --kannada
python3 "$A/bcir-uc9-kannada/verify.py" --bcir . --replay build/uc9-eighteen \
    --training build/kannada-fits --lexical build/kannada-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next build — UC-9 Malayalam.** Preserve all eighteen controls and
the reader. Check three vowel decompositions, chillu letters, virama,
digits, fractions and source spans. The eleven nonspacing marks allow
the usual Mn sample.
