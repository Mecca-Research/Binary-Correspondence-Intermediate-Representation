# UC-9 Devanagari

The [Devanagari profile](../../UNICODE_LANGREF.md#149-uc-9-devanagari)
adds 170 characters to the Unicode 17 catalog. All ten earlier profiles
remain available and Latin stays the default. The direct SLM-7 models
learn character properties. The separate retrieval study keeps the
reader fixed across eleven catalogs.

## Unicode and database

| Measurement | NKo control | Devanagari |
|---|---:|---:|
| Generation | `g-9b746060ac783b17` | `g-d7b86563b65f0362` |
| Records | 5,265 | 5,435 |
| Blocks / parts | 43 / 59 | 46 / 62 |
| JSONL bytes | 4,977,776 | 5,132,799 |
| Manifest bytes | 127,327 | 132,889 |
| Joint statistics bytes | 69,884 | 72,545 |
| Populated / possible cells across 171 pairs | 3,961 / 12,251 | 4,109 / 12,935 |
| Locator bytes | 73,710 | 76,090 |
| DER bytes | 699,064 | 719,469 |
| Records per DER table | 4,096 + 1,169 | 4,096 + 1,339 |
| Remaining bytes under 1 MiB | 349,512 | 329,107 |

The three blocks add 128, 32 and 10 assigned scalars. A script filter
for Deva returns 164 rows. The four Inherited accents and two Common
dandas retain their Unicode script assignments. The [database checks](../unicode/repertoire_checks.py)
rebuild indexes, numeric order and joint counts. All earlier records
are checked by stable ID. The native C and C++ checks cover the catalog
and existing Unicode engines.

### Canonical forms and boundaries

The [script checks](../unicode/devanagari_checks.py) exercise all eight
composition exclusions U+0958–U+095F in NFC, NFD, NFKC and NFKD. Both
scalars of the normalized `क़` point back to the same three bytes if
the source used `क़`. Conversely, `ऱ` composes to `ऱ` with two distinct
source spans. A run of 64 virama and nukta pairs on each side of a
class-zero vowel sign tests stable ordering within each side.

UAX #29 GB9c keeps a consonant, virama and a following consonant in one
grapheme. Each of the 53 possible consonants appears on both sides of
the virama, for 2,809 strings. Word and grapheme boundaries agree with
the expected endpoints at all ten UTF-8 splits per string. Additional
checks cover spacing marks, stacked conjuncts, interrupted chains and
both joining controls. UAX #9 omits the controls from its visual order.
Normalization retains their logical byte ranges. Strict IDNA checks
both permitted and rejected joining contexts.

## Direct SLM-7 training

The [uncased-script procedure](prealign_data.py) samples NFC-stable
letters, nonspacing marks and lowercase Latin distractors in digest
order. The 80 training pairs use 20 letters, eight marks and 20
distractors. The 24 held-out pairs use six other letters, two other
marks and six other distractors. Each letter pairs with itself, another
letter, a mark and a Latin distractor. The label tests agreement in
script and broad Unicode category.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 14 | 17 | 14 | 45 | 27 | 223 |
| Shuffled | 18 | 13 | 17 | 48 | 30 | 380 |
| Aligned | 22 | 22 | 22 | 66 | 48 | 710 |

The aligned models classified 14/18 different-letter pairs, 16/18
letter-mark pairs and 18/18 Latin distractors correctly. All nine
models classified the identity pairs correctly. The aligned arm has
access to the properties scored by field reconstruction. Each seed
repeats the same held-out examples. The experiment measures character
properties and cannot establish fluency or general retrieval quality.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2612 | 0.4824 | 0.5659 |
| Shuffled | 0.3292 | 0.5505 | 0.6851 |
| Aligned | 0.2906 | 0.3521 | 0.5771 |

Aligned features gave the lowest mean absolute error on secondary
collation distance. The feature-free control had the lowest primary
and tertiary errors. Each width-32 model ran 64 full-batch AdamW
steps. A step-32 resume matched the remaining losses, gradient norms,
final weights and optimizer moments. A second run reproduced the
training files byte for byte on the same host. The 45 earlier RTL
fits also reproduced. No retrieval example entered training.

## Frozen reader

The [transfer runner](hebrew_arabic_transfer.py) adds `--devanagari`
to the previous profile options. It compares the original 4→16→2
reader across eleven profiles, 14 panels and two source revisions.
The earlier profiles reproduce 76,510 archived outcomes. Catalog bindings
change across profiles. The reader already used decoded UTF-8 and its
answers, ranks, scores and cited spans stay the same.

The new profile covers both fields in 16/16 Devanagari queries, up from
0/16. Its vocabulary has 5,642 IDs. Three warm opens had a median of
27.88 ms. The Q15 query remains `[-5525, -22283, 17325, 15700]`.
The Deva filter returns ten results on the new catalog and zero on the
previous ones. The checks compare the top ten with exhaustive scoring
and replay the DER evidence.

| Devanagari search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 28 | 14 | 14 | 23.05 |
| Bigram | 0 | 32 | 16 | 16 | 24.54 |
| Structured | 32 | 32 | 16 | 16 | 24.03 |
| Hybrid | 32 | 32 | 16 | 16 | 26.12 |

A change requires the right answer in both revisions. Raw proposals
use the original 0.5 threshold. The independent selector requires an
exact subject and relation among the candidates and replays the original
bytes before releasing a citation.

### Lexical ties

The bag of terms treats reversed fields alike. Different subjects can
also fall in the same term bucket. For zero-based case 8, rows 33, 35,
39 and 41 tie. Row 41 is correct. For case 14, rows 0, 2, 45 and 47
tie. Row 47 is correct. Both targets rank fourth in both revisions.
The reader and selector abstained at the primary cutoff of three.

The [depth diagnostic](thaana_lexical.py) replays these examples on
Latin and Devanagari. Each catalog tracked 14/16 changes at k=3 and
16/16 at k=4 and k=8. These 192 probes count separately. Choosing a
production cutoff would require independent examples.

### Notices and access

The [constructed Hindi notices](../unicode/devanagari_notices.py)
cover two revisions of a local file, a download and a link. Queries
test alternate canonical spellings, missing nukta or virama, literal
digits, a lookalike flight code, qualifiers and quoted word order.
Danda and double danda stay attached to the cited source sentence.

Across both revisions, each provider ranked 14/16 supported passages
first, cited 16/16, clarified 4/4 ambiguities, withheld 10/10 unsupported
answers and tracked all four changes. The earlier technical hybrid
control cited 9/12 within its first three results.

Each profile contributes 5,376 transfer decisions, 1,120 transfer
denials, 299 original passage outcomes and nine sets of 165 notice
outcomes. The 91,080 total includes the 76,510 prior outcomes. All
20,790 denied requests withheld both text and citations. The controls
cover missing grants, stale revisions and revocations.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-v1
python3 "$U/verify_unicode.py" --group devanagari
python3 "$U/verify_unicode.py" --group devanagari-notices
python3 "$U/native_build.py" --profile "$P" --out build/devanagari-native
python3 "$U/verify_native.py" --built build/devanagari-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/devanagari-fits --devanagari
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-eleven --devanagari
python3 "$S/thaana_lexical.py" "$A" build/devanagari-lexical.json --devanagari
python3 "$A/bcir-uc9-devanagari/verify.py" --bcir . --replay build/uc9-eleven \
    --training build/devanagari-fits --lexical build/devanagari-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next is UC-9 Bengali.** Keep all eleven profiles. Check nukta
exclusions, two-part vowel signs, virama conjuncts and byte spans.
There are 2,757 record slots and 329,107 DER bytes left.
