# UC-9 Gurmukhi

The [Gurmukhi profile](../../UNICODE_LANGREF.md#1411-uc-9-gurmukhi)
adds all 80 assigned characters in U+0A00–U+0A7F to the Unicode 17
catalog. Latin remains the default. The twelve earlier profiles are
controls for the same frozen reader. A separate SLM-7 experiment
trains nine character-pair models.

## Catalog and Unicode behavior

| Measurement | Bengali control | Gurmukhi |
|---|---:|---:|
| Generation | `g-cf3a5733856174bb` | `g-6a211f73bf90c6f2` |
| Records | 5,531 | 5,611 |
| Blocks / parts | 47 / 63 | 48 / 64 |
| JSONL bytes | 5,218,674 | 5,290,661 |
| Manifest bytes | 134,792 | 136,563 |
| Joint statistics bytes | 73,504 | 74,335 |
| Populated / possible cells across 171 pairs | 4,189 / 13,224 | 4,253 / 13,515 |
| Locator bytes | 77,434 | 78,554 |
| DER bytes | 730,503 | 739,592 |
| Records per DER table | 4,096 + 1,435 | 4,096 + 1,515 |
| Remaining bytes under 1 MiB | 318,073 | 308,984 |

The [catalog checks](../unicode/repertoire_checks.py) compare prior
records by stable ID and reconstruct index counts, numeric order and
the joint statistics. Filtering by script Guru returns 51 letters,
14 nonspacing marks, four spacing marks, ten decimal digits and one
punctuation character. The 48 unassigned positions have no records.
The C and C++ checks cover the catalog and native Unicode engines.

### Why virama and addak have the same grapheme endpoints

The [script checks](../unicode/gurmukhi_checks.py) exercise all
2,601 ordered pairs of Lo letters with each of two intervening marks.
U+0A4D virama and U+0A71 addak both have Indic_Conjunct_Break=Extend.
Neither triggers the GB9c rule that joins the consonants in the
Bengali and Devanagari tests. In `ਕ੍ਖ` and `ਪੱਕ` the mark joins
the first letter. The next grapheme starts at byte 6. The word ends
at byte 9. Both sets of endpoints hold at all ten UTF-8 splits of
each of the 5,202 strings.

The tests also cover stacked marks, both joining controls, tippi,
bindi and nine vowel signs. The vowel in `ਕਿ` follows its base in
logical order. Its source bytes are [3, 6). Strict IDNA accepts both
joining controls after virama and rejects invalid joining contexts.
The identifier checks reject mixed-script and mixed-digit inputs.

### Nukta and byte provenance

U+0A33, U+0A36, U+0A59, U+0A5A, U+0A5B and U+0A5E expand to a base
plus U+0A3C under all four normalization forms. The two normalized
scalars of `ਖ਼` share one three-byte span. In `ਖ਼`, each has its own
span. U+0A5C RRA remains distinct from DDA with nukta. Normalization
moves nukta (class 7) before virama (class 9). Runs of 64 marks on
each side of addak or a vowel sign test that class-zero boundaries
survive this reordering.

## Direct SLM-7 training

The [pair sampler](prealign_data.py) orders NFC-stable letters, marks
and lowercase Latin distractors by digest. The 80 training pairs use
20 letters, eight marks and 20 distractors. The 24 held-out pairs
use six other letters, two other marks and six other distractors.
Each letter pairs with itself, a different letter, a mark and a Latin
distractor. The label tests agreement in script and broad category.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 14 | 18 | 15 | 47 | 29 | 240 |
| Shuffled | 16 | 15 | 17 | 48 | 30 | 498 |
| Aligned | 23 | 20 | 22 | 65 | 47 | 718 |

Aligned features improved the held-out total by 25 percentage points
over features off. That arm scored 18/18 on identical pairs, 14/18
on different letters, 16/18 on letter-mark pairs and 17/18 on Latin
distractors. The models see the properties scored in aligned field
reconstruction. Each seed repeats the same 24 examples, so the 72
decisions do not represent 72 independent cases. These measurements
cannot establish Punjabi fluency.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.1945 | 0.4656 | 0.4063 |
| Shuffled | 0.2870 | 0.3923 | 0.3575 |
| Aligned | 0.2752 | 0.3855 | 0.3269 |

Turning features off gave the lowest primary collation error.
Aligned features gave the lowest secondary and tertiary errors.
Each width-32 model ran 64 full-batch AdamW steps. Resuming from
step 32 reproduced losses, gradient norms, final weights and optimizer
moments. The nine fits and 63 earlier fits from Hebrew through Bengali
reproduced byte for byte on the same host. Training used no retrieval
examples.

## Frozen reader and citations

The [transfer runner](hebrew_arabic_transfer.py) uses the original
4→16→2 reader on 16 panels and two revisions. All 106,908 earlier
outcomes reproduced. The reader already operated on decoded UTF-8.
Rankings, scores, proposals and cited spans stayed fixed while the
catalog bindings changed.

Both query fields have full scalar coverage for 16/16 Gurmukhi
queries, up from 0/16. The vocabulary has 5,822 IDs. The median
of three warm opens was 28.31 ms. With the unchanged Q15 query
`[-5525, -22283, 17325, 15700]`, the Guru filter returns ten results
on this catalog and zero on the preceding twelve. The checks compare
the results with exhaustive scoring and replay the DER evidence.

| Gurmukhi search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 32 | 14 | 16 | 24.77 |
| Bigram | 0 | 32 | 14 | 16 | 23.12 |
| Structured | 32 | 32 | 14 | 16 | 24.17 |
| Hybrid | 32 | 32 | 14 | 16 | 26.85 |

A change counts only if both revisions return the right value.
The reader proposes an answer at 0.5. Independently, the selector
requires the exact subject and relation among admitted candidates
and checks the original source bytes before releasing a citation.

### Why the reader abstained with the correct row present

In zero-based cases 8 and 9 the subject `ਸ਼ਾਮ੦੮` or `ਸ਼ਾਮ੦੯` and the
relation `ਸ਼ਹਿਰ` share two of eleven distinct boundary-marked bigrams.
Even with only the exact row present, the reader receives
`[1, 2/11, 2/11, 1]` and scores it below 0.5. This accounts for the
four abstentions across two revisions. The structured and hybrid
methods had already ranked the target first. The [depth diagnostic](thaana_lexical.py)
repeats the lexical cases on Latin and Gurmukhi. Three, four and eight
candidates each gave 14/16 raw and 16/16 verified changes. The 192
depth probes count separately.

The Modular-AI archive independently computes the reader scores from
the original weights and captures. The following post-hoc test changes
only the indicated cross-field inputs in the single-candidate controls.

| Reader input | Score on the four abstentions | Exact accepted / 32 | Negative controls accepted / 96 |
|---|---:|---:|---:|
| Original | 0.088663 | 28 | 0 |
| Zero subject against candidate relation | 0.984982 | 32 | 0 |
| Zero relation against candidate subject | 0.411348 | 28 | 0 |
| Zero both cross-field inputs | 0.997389 | 32 | 0 |

The effect depends on which input changes. As in the earlier
[Armenian diagnostic](UC9_ARMENIAN_GEORGIAN.md#why-the-reader-abstained),
these examples justify testing on independent subjects and relations.
The primary study kept the original features, weights and threshold.

### Punjabi notices and denials

The [constructed Punjabi notices](../unicode/gurmukhi_notices.py)
use two revisions of a file, a download and a link. A query with
`ਅਖ਼ਬਾਰ` must cite the captured spelling `ਅਖ਼ਬਾਰ`. Removing nukta,
omitting addak, substituting ASCII digits or changing BC17 with a
lookalike character must withhold the answer. Qualifiers and quoted
word order distinguish ambiguous routes and teams. U+0A76 separates
terms within a sentence. Danda and double danda end sentences.

Each provider ranked 14/16 supported passages first, cited 16/16,
clarified 4/4 ambiguities, withheld 10/10 unsupported answers and
tracked all four changes. The earlier technical hybrid control cited
9/12 within the first three results. These constructed examples
cannot measure general retrieval quality.

Each profile contributes 6,144 transfer decisions, 1,280 transfer
denials, 299 original passage outcomes and eleven sets of 165 notice
outcomes. The 123,994 total includes all 106,908 prior outcomes.
All 28,600 denied requests withheld text and citations. The checks
cover missing grants, stale revisions and revocations.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-v1
python3 "$U/verify_unicode.py" --group gurmukhi
python3 "$U/verify_unicode.py" --group gurmukhi-notices
python3 "$U/native_build.py" --profile "$P" --out build/gurmukhi-native
python3 "$U/verify_native.py" --built build/gurmukhi-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/gurmukhi-fits --gurmukhi
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-thirteen --gurmukhi
python3 "$S/thaana_lexical.py" "$A" build/gurmukhi-lexical.json --gurmukhi
python3 "$A/bcir-uc9-gurmukhi/verify.py" --bcir . --replay build/uc9-thirteen \
    --training build/gurmukhi-fits --lexical build/gurmukhi-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next is UC-9 Gujarati.** Retain all thirteen controls. Check
nukta and virama order, vowel signs, conjunct boundaries, digits
and original byte spans. The two DER tables have 2,581 slots and
308,984 bytes left.
