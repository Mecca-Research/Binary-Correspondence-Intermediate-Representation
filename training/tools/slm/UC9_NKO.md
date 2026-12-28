# UC-9 NKo

The [NKo profile](../../UNICODE_LANGREF.md#148-uc-9-nko) admits the 62
assigned characters in U+07C0–U+07FF. Latin remains the default and
the nine earlier generations remain available. The direct SLM-7 fits
measure Unicode properties. A separate study replays the frozen reader
on all ten generations.

## Unicode and storage

| Measurement | Thaana control | NKo |
|---|---:|---:|
| Generation | `g-d8a3d1194d92af72` | `g-9b746060ac783b17` |
| Records | 5,203 | 5,265 |
| Blocks / parts | 42 / 58 | 43 / 59 |
| JSONL bytes | 4,922,869 | 4,977,776 |
| Manifest bytes | 125,635 | 127,327 |
| Joint statistics bytes | 69,125 | 69,884 |
| Populated / possible cells across 171 pairs | 3,891 / 11,970 | 3,961 / 12,251 |
| Locator bytes | 72,842 | 73,710 |
| DER bytes | 692,229 | 699,064 |
| Records per DER table | 4,096 + 1,107 | 4,096 + 1,169 |
| Remaining bytes under 1 MiB | 356,347 | 349,512 |

The [catalog checks](../unicode/repertoire_checks.py) rebuild postings,
numeric order, joint statistics and row digests. Stable IDs resolve to
the same data in the pinned UCD, JSONL and DER. The native C and C++
witnesses cover all 5,265 records. Joining and display run in the
Python reference.

The [NKo checks](../unicode/hebrew_arabic_checks.py) pair each of 33
dual-joining letters with all ten nonspacing signs and add a second
letter. They verify the word and grapheme boundaries at every byte
split of all 330 strings. They also test LAJANYALAN, joining controls,
mixed-direction brackets, confusables and IDNA. The ten decimal digits
have bidi class R. Display reverses their positions and preserves each
digit's two-byte source range. NFC reorders a high tone followed by
the lower-class nasalization sign. The query can use the canonical
order and still cite the original bytes.

## Direct SLM-7 training

[The input builder](prealign_data.py) sorts eligible scalars by the
digest of their UTF-8 spelling. The training split uses 20 letters,
eight marks and 20 Latin distractors. The held-out split uses six
different letters, two different marks and six different distractors.
Each letter forms four pairs, with itself, another letter, a mark
and a Latin distractor. The label tests agreement in broad category
and script. Each seed uses the same 80 training and 24 held-out pairs.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 15 | 19 | 16 | 50 | 32 | 288 |
| Shuffled | 18 | 16 | 16 | 50 | 32 | 487 |
| Aligned | 22 | 22 | 24 | 68 | 50 | 716 |

The aligned models got 15/18 different-letter pairs, 17/18 letter-mark
pairs and 18/18 Latin distractors right. All nine models got every
identity pair right. The aligned arm can see the properties used to
score field reconstruction. The 72 decisions repeat 24 examples across
three seeds. These measurements cannot establish language fluency or a
change in retrieval quality.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2274 | 0.5547 | 0.6488 |
| Shuffled | 0.2207 | 0.6367 | 0.6945 |
| Aligned | 0.2621 | 0.5305 | 0.6247 |

Aligned features gave the lowest mean absolute error on secondary and
tertiary collation distances. The shuffled control had the lowest
primary error. Each width-32 model took 64 full-batch AdamW steps.
Resuming at step 32 reproduced the remaining losses, gradient norms,
weights and optimizer moments. A second run reproduced all nine sets
of training files byte for byte on the same host. The 27 earlier RTL
fits and nine Thaana fits also reproduced exactly. No passage entered
training. The reader, decoder and four-layer GQA control stayed fixed.

## Frozen retrieval

[The transfer runner](hebrew_arabic_transfer.py) keeps the earlier
seven-, eight- and nine-profile runs available. With `--nko` it runs
the original 4→16→2 reader on 13 panels and two revisions at all ten
profiles. The first nine profiles reproduce 63,198 earlier outcomes.
Catalog bindings change between profiles. Answers, scores, ranks and
cited source ranges stay the same across them.

The NKo profile covers both fields of all 16 NKo queries, up from zero
on each earlier catalog. Its vocabulary contains 5,467 IDs. The median
warm catalog open took 28.50 ms over three reads. The Q15 query remained
`[-5525, -22283, 17325, 15700]`. The Nkoo filter returns ten results
on this catalog and zero on the others. The gate compares each top ten
with exhaustive scoring and replays its DER recording. The frozen reader
already consumed decoded UTF-8.

| NKo method | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 26 | 13 | 13 | 22.17 |
| Bigram | 0 | 32 | 16 | 16 | 26.89 |
| Structured | 32 | 32 | 16 | 16 | 25.50 |
| Hybrid | 32 | 32 | 16 | 16 | 25.78 |

A change requires the correct value on both revisions. Raw proposals
use the reader's original 0.5 threshold. The independent selector
requires the exact subject and relation among the ranked facts and
replays the supporting bytes before release.

### Three lexical misses

The lexical bag of terms gives a subject and relation the same score
when the fields are reversed. Different subjects can also occupy the
same term bucket. A four-way tie places the target for zero-based case
4 fourth. A six-way tie places the targets for cases 2 and 8 fourth
and sixth. Both the reader and selector abstained on these three cases
at k=3 on both revisions. Structured and hybrid retrieval put the
correct row first in every case.

The [depth diagnostic](thaana_lexical.py) ran on the Latin and NKo
catalogs. Both returned 13/16 correct changes at k=3, 15/16 at k=4 and
16/16 at k=8. These 192 probes use the same examples and count separately.
The primary study retains k=3. An independent panel would be needed to
select a serving depth.

### Passages and access

The [constructed notices](../unicode/nko_notices.py) use files,
downloads and links. They test native digits, currency, a missing
tone, a lookalike flight code, phrase order and qualifiers. On the two
revisions each provider ranked 14/16 supported passages first, cited
16/16, clarified 4/4 ambiguous requests, withheld 10/10 unsupported
answers and tracked all four changed facts. The earlier technical
hybrid control cited 9/12 targets within its first three results.

Each profile contributes 4,992 transfer decisions, 1,040 transfer
denials, 299 original passage outcomes and eight sets of 165 notice
outcomes. The 76,510 total includes 63,198 prior outcomes. All 17,350
denied requests withheld both text and citations. Checks cover missing
grants, stale revisions and revocation.

## Reproduction

Use fresh paths in BCIR with Modular-AI alongside it. The archive
contains the earlier controls and the new results under
`BCIR Model Training/bcir-uc9-nko`.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-v1
python3 "$U/verify_unicode.py" --group nko
python3 "$U/verify_unicode.py" --group nko-notices
python3 "$U/native_build.py" --profile "$P" --out build/nko-native
python3 "$U/verify_native.py" --built build/nko-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/nko-fits --nko
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-ten --nko
python3 "$S/thaana_lexical.py" "$A" build/nko-lexical.json --nko
python3 "$A/bcir-uc9-nko/verify.py" --bcir . --replay build/uc9-ten \
    --training build/nko-fits --lexical build/nko-lexical.json
```

Timing is indicative on an Intel Xeon Platinum 8573C guest with a
two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes elapsed time and peak RSS. Exact weight
replay depends on CPU and numerical libraries.

**Next is UC-9 Devanagari.** Keep all ten generations. Test nukta and
virama ordering, composition exclusions and GB9c conjunct boundaries.
The two tables leave 2,927 record slots and 349,512 bytes.
