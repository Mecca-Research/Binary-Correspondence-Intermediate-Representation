# UC-9 Hebrew and Arabic

The [Hebrew](../../UNICODE_LANGREF.md#144-uc-9-hebrew) and
[Arabic](../../UNICODE_LANGREF.md#145-uc-9-arabic) generations extend
the [Georgian control](UC9_ARMENIAN_GEORGIAN.md). These opt-in profiles
make the new queries available to the scalar tokenizer and SLM-7 feature
adapter. The frozen reader could already retrieve the decoded UTF-8.
It gave identical scores, ranks, answers and citation offsets on all
seven profiles. This experiment measures coverage and replay consistency.

## Catalog admission

| Measure | Georgian control | Hebrew | Arabic |
|---|---:|---:|---:|
| Generation | `g-a8643511088e25a6` | `g-6482ad0a3923ee75` | `g-4872df60e3e10965` |
| Records | 3,573 | 3,661 | 5,065 |
| Blocks / parts | 30 / 38 | 31 / 39 | 39 / 55 |
| Data bytes including sidecars | 4,769,650 | 4,883,233 | 6,800,778 |
| JSONL bytes | 3,368,418 | 3,447,419 | 4,798,073 |
| Catalog manifest bytes | 94,754 | 96,638 | 120,892 |
| Joint statistics bytes | 56,266 | 57,201 | 67,233 |
| Populated / possible cells across 171 pairs | 3,141 / 8,974 | 3,220 / 9,225 | 3,772 / 11,291 |
| Locator bytes | 50,022 | 51,254 | 70,910 |
| DER bytes | 460,328 | 470,277 | 676,448 |
| Records per DER table | 3,573 | 3,661 | 4,096 + 969 |
| Remaining DER bytes | 588,248 | 578,299 | 372,128 |
| Warm reopen median, ms | 19.39 | 20.39 | 25.03 |
| Scalar vocabulary IDs | 3,753 | 3,841 | 5,267 |

The denominator sums the products of both marginal cardinalities for
each indexed column pair. The [catalog checks](../unicode/repertoire_checks.py)
rebuild postings, counts, numeric order and every earlier row pin. The
independent assignment check excludes noncharacters using PropList.
U+FDD0–U+FDEF have ages inside Arabic Presentation Forms-A and no records.
The original DER table still holds at most 4,096 rows. The new root
checks the split, global order and a single 1 MiB budget. Both native
builds index the complete pinned image and reconstruct every record
from field reads. Their existing normalization, segmentation, IDNA,
security, collation, training and registry tests run on both images.

## Right-to-left text

The [new pins](../../formats/unicode/ucd/rtl/17.0.0/PINS.json) include
the Unicode 17 bidi classes, bracket pairs, mirroring, Arabic shaping
and both conformance suites. The [reference implementation](../unicode/bidi.py)
checks the 91,707 character vectors and all 770,241 requested directions
of the 490,846 class vectors through L2. Test L3 mark placement and L4
mirroring separately, including the UTS #39 section 4 confusable pair.
The [display mapping](../unicode/rtl.py) returns each visual slot's
original scalar and byte range. Neither the index nor the citation
uses visual order. Keep the original spelling when NFC combines an
Arabic letter and hamza or reorders points on a Hebrew letter.

Joining tests cover transparent marks, right-joining letters, ZWNJ
and ZWJ. The new bidi and joining algorithms run in the Python reference
path. Native catalog parity does not include a native implementation
of those algorithms. The display scope is one unwrapped paragraph.
Font shaping and multi-line layout remain outside this slice.

## Paired transfer

The [runner](hebrew_arabic_transfer.py) verifies the four predecessor
archives and the frozen 4→16→2 reader. For each of five prior profiles
it compares 4,042 archived outcomes and the tokenizer, SLM-7 feature
tables and SLM-5 category tensor. The original Q8 weights still yield
the Q15 query `[-5525, -22283, 17325, 15700]`. Script filters return
zero hits before admission and ten after. The runner compares these
rankings with exhaustive scores and replays their DER envelopes.

| New panel | Fully covered on Georgian | Hebrew | Arabic | Verified switches per ranked method |
|---|---:|---:|---:|---:|
| Hebrew | 0/16 | 16/16 | 16/16 | 16/16 |
| Arabic | 0/16 | 0/16 | 16/16 | 16/16 |
| Hebrew, Arabic and Latin in one key | 0/16 | 0/16 | 16/16 | 16/16 |

A switch requires the correct value in both revisions of a changing
fact. Every profile repeated ten panels with four retrieval methods
and eight controls. The following medians include retrieval, reading
and replay on the final profile, 32 reads per cell.

| Panel | Lexical ms | Bigram ms | Structured ms | Hybrid ms |
|---|---:|---:|---:|---:|
| Hebrew | 27.80 | 26.15 | 26.96 | 30.02 |
| Arabic | 25.78 | 26.97 | 26.08 | 28.74 |
| Mixed RTL | 25.57 | 26.49 | 26.63 | 27.76 |

On [two revisions of each new notice set](../unicode/hebrew_arabic_notices.py),
each of lexical, bigram and hybrid ranked the correct passage first
14/16 times, cited 16/16, clarified 4/4, abstained 10/10 and changed
4/4 revised answers. Cases include literal flight codes, quoted names
in reversed order, scoped qualifiers and negation. On the older 223
technical passages, hybrid still found 12/12 targets within three
candidates but cited only 9/12. Three requests ended in abstention.

Per generation the archive contains 3,840 transfer cases, 800 transfer
denials, 299 original document outcomes and five sets of 165 notices
including denials. Across 40,348 outcomes, all 8,890 ungranted, stale
or revoked requests withheld text and citations. Repeating the same
constructed questions under seven bindings limits generalization.
No backbone weights changed. Keep four-layer GQA as the recall baseline.

## Reproduction

From BCIR, with the four prior Modular-AI archives alongside the new
study, choose fresh output directories. See the study in Modular-AI at
`BCIR Model Training/bcir-uc9-hebrew-arabic` for the evidence and verifier.

```sh
U=training/tools/unicode
R=build/training/unicode/uc9
python3 "$U/verify_unicode.py" --group bidi
for stage in hebrew arabic
do
    p=latin-greek-cyrillic-armenian-georgian-hebrew-v1
    if [ "$stage" = arabic ]; then p=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-v1; fi
    python3 "$U/generation.py" --publish --root "$R" --profile "$p"
    python3 "$U/verify_unicode.py" --group "$stage"
    python3 "$U/native_build.py" --out "build/$stage-native" --profile "$p"
    python3 "$U/verify_native.py" --built "build/$stage-native"
done
python3 "$U/verify_unicode.py" --group hebrew-arabic-notices
STUDIES="../Modular-AI/BCIR Model Training"
MKL_CBWR=COMPATIBLE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    PYTHONPATH=.:training/tools python3 training/tools/slm/hebrew_arabic_transfer.py \
    "$STUDIES" build/uc9-seven
python3 "$STUDIES/bcir-uc9-hebrew-arabic/verify.py" --bcir . --replay build/uc9-seven
```

Timings are indicative (class `wall`) on one Linux x86-64 guest with
nine visible AMD EPYC 9V74 vCPUs, 10,206,448 KiB visible RAM, Python
3.12.16, CPU PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0. Torch
used one thread. Warm reopen is the median of three cached reads.
The process peaked at 465,524 KiB RSS. Profiles ran in fixed order.

**Next is UC-9 Syriac.** Keep all seven controls. Add Syriac and
Syriac Supplement, test script-specific joining rules and repeat the
logical-span and changed-fact comparisons. Recheck both page capacity
and total bytes. Hardware optimization remains deferred.
