# UC-9 Syriac and the direct RTL feature study

The [Syriac profile](../../UNICODE_LANGREF.md#146-uc-9-syriac) adds
77 scalars in Syriac and 11 in Syriac Supplement. The seven prior
catalogs and the UC-8b reader remain fixed. The separate training
experiment below uses Unicode properties as its only data.

## Catalog

| Measure | Arabic control | Syriac |
|---|---:|---:|
| Generation | `g-4872df60e3e10965` | `g-196fe5442220e7fd` |
| Rows | 5,065 | 5,153 |
| Blocks / parts | 39 / 55 | 41 / 57 |
| JSONL bytes | 4,798,073 | 4,877,875 |
| Manifest bytes | 120,892 | 124,100 |
| Joint statistics bytes | 67,233 | 68,536 |
| Populated / possible cells across 171 pairs | 3,772 / 11,291 | 3,849 / 11,691 |
| Locator bytes | 70,910 | 72,142 |
| DER bytes | 676,448 | 686,662 |
| DER pages | 4,096 + 969 | 4,096 + 1,057 |
| Remaining bytes under 1 MiB | 372,128 | 361,914 |

The denominator sums the products of the marginal cardinalities for
each indexed column pair. The [catalog checks](../unicode/repertoire_checks.py)
rebuild postings, pair counts, numeric order, every predecessor row
digest and both wire representations. They confirm all assigned Syrc
scalars belong to the two intervals. Sixty have bidi class AL and 28
have class NSM. No change to the ASN.1 schema or the row limit was needed.

[Joining rules](../unicode/rtl.py) follow
[Unicode 17 §9.3](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-9/)
S1–S3. The [tests](../unicode/hebrew_arabic_checks.py) distinguish
word-final Alaph after a left connection, an ordinary right-joining
letter, and each Dalath Rish member. They include transparent marks on
both sides, ZWJ, ZWNJ and Malayalam LLA. The same marked word has
different visual and NFC permutations. Each maps back to the original
bytes. Identifier, confusable, IDNA and collation checks remain separate.
Contextual forms are Python reference results. Native parity covers the
catalog and existing native engines. Font rendering is outside the study.

## Frozen retrieval

Adding Syriac made all 16 subject and relation pairs available to
the scalar tokenizer. None were covered on the first seven generations.
The vocabulary now has 5,355 IDs. The median of three warm catalog
opens was 26.84 ms. The SLM-5 Q15 query remained
`[-5525, -22283, 17325, 15700]`. The Syrc filter returned zero candidates
before admission and ten afterward. The runner checked each lookup
against exhaustive scores and replayed its DER envelope.

The original 4→16→2 reader used decoded UTF-8 on all eight profiles.
Each of the four ranked methods returned the correct supported value
in both revisions for 16/16 Syriac pairs even before scalar admission.
The seven earlier bindings reproduced all 40,348 prior decisions.
Scores, answers and logical citation offsets stayed fixed across profiles.
No improvement in retrieval can be attributed to the new rows.

| Syriac retrieval | First / 32 | In top three / 32 | Raw switches / 16 | Verified / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 32 | 14 | 16 | 23.73 |
| Bigram | 0 | 32 | 14 | 16 | 24.46 |
| Structured | 32 | 32 | 14 | 16 | 23.66 |
| Hybrid | 32 | 32 | 14 | 16 | 27.51 |

For cases 10 and 11 the reader abstained on both revisions. The correct
candidate scored 0.08866 against the fixed 0.5 threshold even when
presented alone. The subject and relation share two of eleven distinct
bigrams. The independent exact-key selector found the right candidate
and replayed its supporting bytes. Neither the cutoff nor the reader
weights changed.

The notice panel contains constructed Syriac labels with native
punctuation, marked names and a mixed-script flight code. Each of
lexical, bigram and hybrid retrieval ranked 14/16 targets first,
cited 16/16, requested clarification in 4/4 ambiguous cases,
abstained on 10/10 unsupported queries and returned all four updates.
On the 223 earlier technical passages hybrid still cited 9/12 at k=3.

Each profile has 4,224 transfer cases, 880 transfer denials, 299
original passage decisions and six sets of 165 timetable outcomes.
Across 51,144 total outcomes, all 11,400 access denials withheld text
and citations. The seven-profile results are a subset of this count.

## Direct SLM-7 experiment

With the correct Unicode features the alignment model classified
206/216 held-out pairs correctly across the three scripts. The shuffled
control scored 154/216 and the feature-free control scored 146/216.
All arms got every identity pair right. Excluding those pairs leaves
152/162, 100/162 and 92/162 respectively. These are repeated measures
on 24 held-out examples per script. They test the model's use of
visible character properties. They cannot establish language fluency,
recall, better retrieval or a reason to change the decoder.

| Script | Features | Pair labels / 72 | Record fields / 720 | L1 MAE | L2 MAE | L3 MAE |
|---|---|---:|---:|---:|---:|---:|
| Hebrew | Off | 51 | 161 | 0.6459 | 0.6249 | 0.7479 |
| Hebrew | Shuffled | 51 | 420 | 0.5637 | 0.6284 | 0.6892 |
| Hebrew | True | 68 | 719 | 0.5087 | 0.4883 | 0.5948 |
| Arabic | Off | 47 | 195 | 0.9920 | 0.9086 | 1.0132 |
| Arabic | Shuffled | 52 | 298 | 0.8243 | 0.7329 | 1.0220 |
| Arabic | True | 70 | 695 | 0.7136 | 0.6195 | 0.7649 |
| Syriac | Off | 48 | 223 | 0.2169 | 0.6203 | 0.7305 |
| Syriac | Shuffled | 51 | 492 | 0.2834 | 0.5884 | 0.6079 |
| Syriac | True | 68 | 718 | 0.2390 | 0.4300 | 0.4195 |

MAE is mean absolute error in edit distance at each of three collation
levels. In Syriac, removing the features gave the lowest primary error.
Keep that control. Each record head reconstructs a field available to
the true-feature arm, so its accuracy measures consistency.

The experiment used each script's first cumulative generation. Within
each script, order NFC-stable characters by SHA-256 of the UTF-8 spelling.
Split 20 training and six held-out letters before drawing partners.
Pair each letter with itself, the next letter in its split, a mark of
the same script and a Latin lowercase letter. The two splits also have
disjoint marks and Latin letters. A positive label requires the same
broad category and script. No case pairs occur. Each split is balanced.

Each of seeds 101, 202 and 303 started three matched direct fits of the
width-32 SLM-7 model. Each fit used 64 full-batch AdamW steps on 80 pairs.
All 27 resumed from step 32 in fresh models and optimizers with identical
remaining losses, gradient norms, final tensor digests and optimizer
moments. Reloading the saved weights also reproduced each model digest.
No passage or retrieval answer trained the model. No router was fitted.

As a regression control, the UC-8b seed-101 direct true-feature run on
this host gave identical training records with the original and revised
code. Both scored 128/128 on the original split. The earlier AMD archive
has a different floating-point tensor digest. The largest absolute
difference in held-out distance predictions was 5.96 × 10⁻⁷. Exact
resume here applies to the same training environment.
## Reproduction

Use a Linux checkout of BCIR next to Modular-AI with all study folders
from `bcir-offline-rag-slm67` through `bcir-uc9-syriac`. Use fresh
output directories. The [RTL training runner](rtl_prealign.py) uses
the same [fit and resume code](prealign.py) as the UC-8b experiment.
The [transfer runner](hebrew_arabic_transfer.py) defaults to the
[seven-profile experiment](UC9_HEBREW_ARABIC.md). Pass `--syriac` to
add the eighth generation.

```sh
U=training/tools/unicode
S=training/tools/slm
STUDIES="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-v1
python3 "$U/verify_unicode.py" --group syriac
python3 "$U/verify_unicode.py" --group syriac-notices
python3 "$U/native_build.py" --profile "$P" --out build/syriac-native
python3 "$U/verify_native.py" --built build/syriac-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/rtl-prealign
python3 "$STUDIES/bcir-uc9-rtl-prealign/verify.py" --replay build/rtl-prealign
python3 "$S/hebrew_arabic_transfer.py" "$STUDIES" build/uc9-eight --syriac
python3 "$STUDIES/bcir-uc9-syriac/verify.py" --bcir . --replay build/uc9-eight
```

The host reported an Intel Xeon Platinum 8573C with three visible CPUs,
a two-CPU quota and 8 GiB memory limit. CPU PyTorch 2.8.0 used one thread
on Python 3.12.14 with NumPy 2.3.5 and safetensors 0.8.0. All elapsed
times are indicative wall times on this guest. The training verifier's
optional byte-for-byte replay assumes the same CPU and software stack.
The retrieval comparison excludes times and peak RSS.

**Next is UC-9 Thaana.** Preserve all eight catalogs and the four-layer
GQA recall baseline. Test combining vowels, sukun, grapheme boundaries,
literal citations and access changes before considering a new reader.
