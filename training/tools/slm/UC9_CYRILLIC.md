# UC-9 Cyrillic and frozen transfer

The [Cyrillic generation](../../UNICODE_LANGREF.md#141-uc-9-cyrillic)
extends [UC-9 Greek](UC9_RESULTS.md) with six Unicode 17 blocks.
The existing profiles remain available. All 16 Cyrillic and all 16
mixed-script questions now fit the record tokenizer. The frozen reader
made the same decisions under all three profiles. These are distinct
results because the offline reader can already retrieve decoded UTF-8
text without a learned representation for every scalar.

## Admission and storage

| Measure | UC-8b Latin | UC-9 Greek | UC-9 Cyrillic |
|---|---:|---:|---:|
| Generation | `g-10d1b427d12456d1` | `g-9a20845889b9087c` | `g-e6f863f6a208ef3c` |
| Assigned rows | 2,285 | 2,802 | 3,308 |
| Primary Cyrl rows | 0 | 0 | 504 |
| Blocks / parts | 16 / 21 | 20 / 27 | 26 / 34 |
| All data bytes | 3,019,567 | 3,726,205 | 4,414,858 |
| Canonical JSONL bytes | 2,129,879 | 2,629,093 | 3,116,610 |
| Catalog manifest bytes | 65,080 | 75,052 | 87,648 |
| Joint statistics bytes | 42,584 | 47,046 | 52,997 |
| Observed / possible joint cells | 2,390 / 5,980 | 2,623 / 6,809 | 2,940 / 8,140 |
| Locator bytes | 31,990 | 39,228 | 46,312 |
| DER bytes | 287,673 | 361,031 | 428,074 |
| Warm reopen median, ms | 17.02 | 22.86 | 28.76 |
| Scalar vocabulary including reserved and intermediate IDs | 2,444 | 2,971 | 3,485 |

The 506 added rows include two inherited marks, U+0485 and U+0486.
A primary-script query selects 485,683 bytes of canonical JSONL including
line feeds. Four other Cyrl characters remain in Phonetic Extensions and
Combining Half Marks. This profile covers 504 of 508 primary Cyrl
characters. Both earlier row sets reproduce their original digests
when selected by block. The 171 joint tables use the same accounting as
[Greek](UC9_RESULTS.md#admission-and-cost). Three warm opens per
generation used the DER cache.

The [catalog checks](../unicode/repertoire_checks.py) and
[Cyrillic regressions](../unicode/cyrillic_checks.py) check source
membership, every row, indexes, DER, casing, decomposition, collation,
UTF-8 origins and split boundaries. The native C/C++ run checked all
3,308 records, the compiled schema, table image, segmentation, IDNA,
normalization, collation, tokenization and registry parity.

## What the additional rows change

The [experiment](cyrillic_transfer.py) rebuilds scalar tokenization,
SLM-7 feature tables and the SLM-5 projection binding per generation.
It reuses the fitted Q8 weights. The Q15 query stayed
`[-5525, -22283, 17325, 15700]`. Global, Grek and Cyrl searches
matched exhaustive scoring. Cyrl returned no records on either control
and ten records on the new profile. The Grek top ten stayed fixed
between the two UC-9 profiles. SLM-6 rejects unsafe identifier proposals
even when the model ranks them first. Literal fields containing visually
similar Latin, Greek and Cyrillic letters retain distinct keys.

| Panel | Queries fully covered, Latin → Greek → Cyrillic | Lexical switches | Bigram switches | Structured switches | Hybrid switches |
|---|---:|---:|---:|---:|---:|
| Latin | 16 → 16 → 16 | 16 | 16 | 16 | 16 |
| Greek | 0 → 16 → 16 | 14 | 16 | 16 | 16 |
| Cyrillic | 0 → 0 → 16 | 14 | 16 | 16 | 16 |
| Mixed | 0 → 0 → 16 | 15 | 16 | 16 | 16 |

Each switch requires the right answer on **both** revisions of a
question. Each column counts successes out of 16 per panel. Raw and
verified switches agreed for the four ranked methods. Each generation
produced 1,536 case records (four panels, two revisions, four methods
and eight controls) and 320 denials. The [Greek archive](https://github.com/Mecca-Research/Modular-AI/tree/e7d94c7ec3aca7cdd3b55f58ed07a90559382f22/BCIR%20Model%20Training/bcir-uc9-greek-transfer)
matched on all 928 earlier records per control outside timing fields.
Across profiles every transfer envelope changed with its generation.
Rankings, scores, spans, answers and denials stayed fixed.

For Cyrillic on the new profile, evidence ranked first on 32/32
structured and hybrid reads, versus 0/32 for bigrams. Bigrams still
retrieved all 32 answers in the candidate set. Median milliseconds
for retrieval plus reading and replay were 30.58 lexical, 30.29
bigrams, 28.87 structured and 32.51 hybrid. This is one ordered CPU
run with small constructed panels. It cannot establish a speedup or
a general language accuracy gain.

## Offline passages

The old 223 technical passages, clarification cases, bilingual notices
and denials reproduced all 299 prior decisions per generation. Hybrid
retrieved 12/12 technical targets at three candidates and cited 9/12.
It abstained on the other three.

The [new notices](../unicode/cyrillic_notices.py) use Russian and
Ukrainian in two revisions of local files, downloads and saved links.
The 15 questions include decomposed spelling, place names with the
same words in different orders, missing qualifiers, unsupported
requests and single-letter substitutions from other scripts.

| Method | Evidence first | Correct citations | Ambiguous | Abstained | Updated answers |
|---|---:|---:|---:|---:|---:|
| Lexical | 14/16 | 16/16 | 4/4 | 10/10 | 4/4 |
| Bigrams | 12/16 | 16/16 | 4/4 | 10/10 | 4/4 |
| Hybrid | 14/16 | 16/16 | 4/4 | 10/10 | 4/4 |

These 90 outcomes and 75 additional denials held on each generation.
No access denial released text or a citation across the 320 transfer,
95 earlier passage and 75 timetable denials per generation. Each
citation is checked against the original source digest and byte range.

## Reproduction

Use the pinned offline reader and Greek results from the Modular-AI
checkout above. Start in the BCIR root with CPU PyTorch, NumPy and
safetensors installed. Choose a fresh output directory.

```sh
U=training/tools/unicode
python3 "$U/verify_unicode.py" --group cyrillic
python3 "$U/verify_unicode.py" --group cyrillic-notices
MKL_CBWR=COMPATIBLE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=.:training/tools python3 training/tools/slm/cyrillic_transfer.py \
  "../Modular-AI/BCIR Model Training" build/cyrillic-transfer
```

The run used an Intel Xeon Platinum 8573C guest, Python 3.12.16,
PyTorch 2.8.0+cpu and one Torch thread. On the first Latin-profile
attempt the default CPU path moved 32 Greek shuffled-control scores
by about 8.15e-10 versus the earlier AMD run. No answer or citation
changed. MKL compatibility mode restored exact comparisons without
a score tolerance. The reader digest was unchanged before and after
the run. No training or hardware optimization was performed.

**Next is UC-9 Armenian**, then Georgian. Keep all three generations
as frozen controls, verify the additional casing and confusable pairs,
and measure capacity again. The current bounded DER format has 788
record slots and 620,502 bytes left. Plan partitioning before a larger
script exceeds either ceiling. Four-layer GQA remains the model
recall baseline.
