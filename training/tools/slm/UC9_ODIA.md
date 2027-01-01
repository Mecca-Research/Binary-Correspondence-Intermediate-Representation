# UC-9 Odia

The [Odia profile](../../UNICODE_LANGREF.md#1413-uc-9-odia) adds all
91 assigned characters in the Unicode 17 Oriya block (U+0B00–U+0B7F).
The fourteen earlier profiles remain controls. Latin stays the default.
Two experiments measure character-pair training and frozen-reader
retrieval separately.

## Catalog and Unicode behavior

| Measurement | Gujarati control | Odia |
|---|---:|---:|
| Generation | `g-e9bf337888172a18` | `g-14e09a7a713b5634` |
| Records | 5,702 | 5,793 |
| Blocks / parts | 49 / 65 | 50 / 66 |
| JSONL bytes | 5,372,512 | 5,453,451 |
| Manifest bytes | 138,387 | 140,128 |
| Joint statistics bytes | 75,218 | 76,024 |
| Populated / possible cells across 171 pairs | 4,321 / 13,808 | 4,390 / 14,103 |
| Locator bytes | 79,828 | 81,102 |
| DER bytes | 749,920 | 760,108 |
| Records per DER table | 4,096 + 1,606 | 4,096 + 1,697 |
| Remaining bytes under 1 MiB | 298,656 | 288,468 |

The [catalog checks](../unicode/repertoire_checks.py) compare every
earlier record by stable ID and reconstruct numeric order, index
counts and joint statistics. The `Orya` filter selects 53 letters,
12 nonspacing marks, nine spacing marks, ten decimal digits, six
fractions and the ISSHAR symbol. The 37 unassigned positions have
no records. The six numbers U+0B72–U+0B77 preserve exact fractions
1/4, 1/2, 3/4, 1/16, 1/8 and 3/16. Native C and C++ checks cover
the catalog and Unicode engines.

### When one scalar has two source spans

The [script checks](../unicode/odia_checks.py) exercise both the
normalization fast path and the full composition algorithm. The AI,
O and AU vowel signs each decompose into E and one additional sign.
Composition retains both original ranges. For example, in `କୌ` the
vowel occupies [3, 6) and [6, 9). In `କୌ` it occupies [3, 6).

RRA and RHA have the opposite behavior. All four normalization
forms expand U+0B5C and U+0B5D into DDA or DDHA followed by nukta.
In `ଓଡ଼ିଆ` both outputs of RRA refer to [3, 6). In `ଓଡ଼ିଆ` the two
ranges are [3, 6) and [6, 9). Both spellings encode as `xn--8gcz5b7fpa`
under strict IDNA. Nukta (class 7) moves before virama (class 9)
without crossing a class-zero sign. The checks retain each mark's
byte range through that reorder.

### Conjuncts and input splits

U+0B4D virama is an Indic_Conjunct_Break Linker. Each of 1,444
ordered pairs of the 38 consonants with intervening virama forms one
grapheme and one word at all ten UTF-8 splits. ZWJ after virama keeps
`କ୍ଷ` together. ZWNJ creates a break before SSA. The three vowel signs
in both spellings after each consonant and KSHA add 2,025 grapheme
split checks. Other checks cover stacked marks, identifiers, decimal
lookalikes, joining contexts and the DER page boundary.

## Direct SLM-7 training

The [sampler](prealign_data.py) orders eligible scalars by digest.
It excludes the two letters that expand under NFC. Training pairs
20 Odia letters with themselves, another letter, a nonspacing mark
or a Latin distractor. Eight marks and 20 distractors make 48
distinct training characters. Evaluation uses six other letters,
two marks and six distractors. These splits give 80 training and 24
held-out pairs. The label tests script and broad category agreement.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 14 | 15 | 15 | 44 | 26 | 217 |
| Shuffled | 17 | 16 | 17 | 50 | 32 | 502 |
| Aligned | 20 | 23 | 23 | 66 | 48 | 718 |

Aligned features improved accuracy by 30.6 percentage points over
features off. The aligned arm scored 18/18 on identical pairs,
14/18 on different letters, 16/18 on letter-mark pairs and 18/18 on
Latin distractors. It sees the properties it reconstructs. The
three seeds repeat the same 24 held-out examples. These measurements
cannot establish Odia fluency.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.1973 | 0.5279 | 0.4397 |
| Shuffled | 0.2397 | 0.6758 | 0.6005 |
| Aligned | 0.2444 | 0.4327 | 0.3076 |

Features off gave the lowest primary collation error. Aligned
features gave the lowest secondary and tertiary errors. The nine
width-32 models each ran 64 full-batch AdamW steps. Resuming at
step 32 reproduced losses, gradient norms, weights and optimizer
moments. Repeating the nine fits and the 81 earlier fits from
Hebrew through Gujarati reproduced the training files byte for byte
on this host. Training used no retrieval examples.

## Frozen reader and citations

The [transfer runner](hebrew_arabic_transfer.py) keeps the original
4→16→2 reader fixed across 18 panels, two revisions and 15 catalog
bindings. The reader already used decoded UTF-8. Rankings, scores,
proposals and cited spans stayed fixed. Full scalar coverage of both
fields grew from 0/16 to 16/16 Odia queries. The vocabulary has
6,008 IDs. The median of three warm opens was 28.16 ms.

With the fixed Q15 query `[-5525, -22283, 17325, 15700]` the `Orya`
filter returns ten results here and zero on the earlier profiles.
The checks verify exhaustive ranking and replay the DER evidence.

| Odia search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 30 | 15 | 15 | 22.19 |
| Bigram | 0 | 32 | 16 | 16 | 23.70 |
| Structured | 32 | 32 | 16 | 16 | 24.07 |
| Hybrid | 32 | 32 | 16 | 16 | 25.01 |

A change counts only if both revisions give the correct value.
The reader proposes an answer at 0.5. Independently, the selector
requires matching subject and relation among admitted candidates
and checks original bytes before releasing a citation.

The lexical bucket pair for `ଓଡ଼ିଆ୦୬` and `ସହର` matched rows 0, 2,
6 and 8. The correct row came fourth in capture order. The top
three omitted it and the reader abstained in both revisions.
Separate [depth probes](thaana_lexical.py) on Latin and Odia
recovered the target at depths four and eight. All 192 probes
count separately. The main comparison retains three candidates.

### Reader sensitivity on district labels

The Modular-AI verifier recomputes 128 single-candidate controls
from the frozen weights and original captures. The reader accepted
all 32 exact rows and rejected 96 negative controls. The controlled
five-letter experiment from [Gujarati](UC9_GUJARATI.md) repeated
with Odia consonants. Its 320 scores cover the same 20 feature
patterns. With two or more shared boundary-marked bigrams the
exact matches fell below the threshold.

A separate test uses eight Odia place names outside the transfer
and notice fixtures. Each name appears alone and with the word
`ଜିଲ୍ଲା` (district) appended to both query and candidate subject.
For each of two relations the test scores the exact row, a different
place, a different relation and a reversal, giving 128 scores.

| Relation | Subject | Exact accepted / 8 | Wrong relation accepted / 8 | Other negatives accepted / 16 |
|---|---|---:|---:|---:|
| ଜିଲ୍ଲାପାଳ | Name | 8 | 8 | 0 |
| ଜିଲ୍ଲାପାଳ | Name + ଜିଲ୍ଲା | 0 | 0 | 0 |
| ମୁଖ୍ୟାଳୟ | Name | 8 | 0 | 0 |
| ମୁଖ୍ୟାଳୟ | Name + ଜିଲ୍ଲା | 8 | 0 | 0 |

With bare names, the reader accepted `ଉପଜିଲ୍ଲାପାଳ` in place of
`ଜିଲ୍ଲାପାଳ`. With the district suffix it rejected even the exact
`ଜିଲ୍ଲାପାଳ` rows. The relation `ମୁଖ୍ୟାଳୟ` retained all exact rows
in both conditions. These authored labels isolate reader behavior
without releasing source text. They cannot estimate failure rates
in production. The primary study keeps the reader, cutoff and
independent verification unchanged.

### Odia notices and denials

The [notices](../unicode/odia_notices.py) use two revisions each
of a file, a download and a link. A query with `ଓଡ଼ିଆ` and `ଖୋଲିବ`
must cite the captured spelling `ଓଡ଼ିଆ` and `ଖୋଲିବ`. A boat query
with `ନୌକା` must cite `ନୌକା`. Removing nukta, replacing AU with O,
using ASCII digits or substituting Cyrillic ES in BC17 requires
abstention. Qualifiers and quoted order resolve ambiguous routes
and teams.

Each provider ranked 14/16 supported passages first, cited 16/16,
clarified 4/4 ambiguities, withheld 10/10 unsupported answers and
tracked all four changes. The earlier technical hybrid control
cited 9/12 within three candidates.

Each profile contributes 6,912 transfer decisions, 1,440 transfer
denials, 299 original passage outcomes and thirteen sets of 165
notice outcomes. The 161,940 total includes all 142,338 previous
outcomes. All 37,650 denied requests withheld text and citations.
The checks cover missing grants, stale revisions and revocations.

## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-v1
python3 "$U/verify_unicode.py" --group odia
python3 "$U/verify_unicode.py" --group odia-notices
python3 "$U/native_build.py" --profile "$P" --out build/odia-native
python3 "$U/verify_native.py" --built build/odia-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/odia-fits --odia
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-fifteen --odia
python3 "$S/thaana_lexical.py" "$A" build/odia-lexical.json --odia
python3 "$A/bcir-uc9-odia/verify.py" --bcir . --replay build/uc9-fifteen \
    --training build/odia-fits --lexical build/odia-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next is UC-9 Tamil.** Keep all fifteen controls. The Tamil block
has three nonspacing and eleven spacing marks. Evaluate a Tamil-only
combined mark sample before drawing ten distinct marks. Check AU,
split vowel signs, virama boundaries, numeric signs and source spans.
The two DER tables have 2,399 slots and 288,468 bytes left.
