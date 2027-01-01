# UC-9 Malayalam and AIS-1 knowledge epochs

Malayalam brings the catalog to 6,176 records. The new [epoch binding](../unicode/LOOKUP.md#knowledge-epochs)
lets the host identify the data, model and permissions behind a result.
The two source revisions have identical vectors but different values.
Each revision gets a distinct epoch. All 2,432 paired Malayalam lookups
retained the original envelopes and delivery decisions.

## Catalog and Unicode behavior

| Measurement | [Kannada](UC9_KANNADA.md) | Malayalam |
|---|---:|---:|
| Generation | `g-41ba48395f3e7523` | `g-e3cfb13698cbb680` |
| Records | 6,058 | 6,176 |
| Blocks / parts | 53 / 69 | 54 / 70 |
| JSONL bytes | 5,690,096 | 5,796,343 |
| Manifest bytes | 145,872 | 147,810 |
| Joint statistics bytes | 78,929 | 79,904 |
| Populated / possible cells across 171 pairs | 4,621 / 15,163 | 4,692 / 15,468 |
| Locator bytes | 84,812 | 86,464 |
| DER bytes | 790,210 | 804,062 |
| Records per DER page | 4,096 + 1,962 | 4,096 + 2,080 |
| Remaining bytes under 1 MiB | 258,366 | 244,514 |

The [catalog checks](../unicode/malayalam_checks.py) reconcile all 118
assigned characters in U+0D00–U+0D7F with `script=Mlym`. They cover
67 letters, 11 nonspacing marks, 12 spacing marks, 10 decimal digits,
13 fractions, three larger numbers and two symbols. U+0D58 retains the
exact rational value 1/160. The catalog has 6,399 scalar vocabulary
IDs. The median of three warm opens was 31.97 ms.

Across all 67 letters the tests split UTF-8 at every byte in both
spellings of O, OO and AU. These 3,417 split points test cluster
boundaries. The normalized `കൊ` from `കൊ` keeps both source intervals
for the vowel sign. The AU length mark alone in `കൗ` remains distinct
from the sign in `കൌ`. The nine chillu letters retain scalar identities
separate from consonant, virama and ZWJ sequences under NFC.

U+0D4D is a conjunct linker. All 1,444 ordered consonant pairs joined
by it form one cluster. ZWJ preserves the cluster in `ക്‍ഷ` while ZWNJ
breaks it in `ക്‌ഷ`. U+0D3B and U+0D3C share the virama's combining
class but cannot act as linkers. The identifier, collation and IDNA
checks use Unicode 17.0 tables on every host.

## Direct SLM-7 training

The [sampler](prealign_data.py) orders NFC-stable scalars by the SHA-256
digest of their UTF-8 bytes. Eleven Mn scalars suffice for the original
mark rule. The 80 training pairs use 20 letters, eight marks and 20
Latin distractors. The 24 evaluation pairs use six disjoint letters,
U+0D00 and U+0D43, and six disjoint Latin distractors. Each seed repeats
that same evaluation set. The target is agreement in script and broad
category.

| Features | Seed 101 / 24 | 202 / 24 | 303 / 24 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 16 | 14 | 17 | 47 | 29 | 273 |
| Shuffled | 18 | 15 | 16 | 49 | 31 | 474 |
| Aligned | 22 | 24 | 23 | 69 | 51 | 716 |

Two aligned errors involved different Malayalam letters and one involved
a mark. Aligned inputs include properties the field head reconstructs.
These results measure character-level classification and reconstruction.
They cannot establish Malayalam fluency or independent text generation.

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.3515 | 0.5093 | 0.5438 |
| Shuffled | 0.3907 | 0.5305 | 0.5421 |
| Aligned | 0.3552 | 0.4019 | 0.4622 |

Feature-off had the lowest primary error. Aligned had the lowest
secondary and tertiary errors. The width-32 models ran 64 full-batch
AdamW steps. Resuming at step 32 reproduced losses, gradient norms,
weights and optimizer moments. All nine fits reproduced byte for byte.
The earlier 117 fits retain their own targets and checkpoints.

## Frozen reader and citations

The [transfer runner](hebrew_arabic_transfer.py) keeps the 4→16→2 reader
fixed across 22 panels, two revisions and 19 profiles. Malayalam scalar
coverage of both query fields rises from 0/16 on every earlier profile
to 16/16 here. The reader already consumes decoded UTF-8. Rankings,
proposals and citations are unchanged across profiles. The Q15 query
`[-5525, -22283, 17325, 15700]` with `script=Mlym` returns U+0D66–U+0D6F
in order on the new profile and no rows on the earlier profiles.

| Malayalam search | First / 32 | Top three / 32 | Raw changes / 16 | Verified changes / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 28 | 14 | 14 | 22.69 |
| Bigram | 0 | 32 | 16 | 16 | 23.83 |
| Structured | 32 | 32 | 16 | 16 | 25.61 |
| Hybrid | 32 | 32 | 16 | 16 | 26.00 |

The table times retrieval, reader and replay in the original path.
Lexical cases 2 (`കോട്ടയം`) and 13 (`കൊടുങ്ങല്ലൂർ`) place the target fourth
in four-way ties in both revisions. At depth three the reader abstains.
Separate depth-four and depth-eight probes recover all 32 answers on
both endpoint profiles. They leave the original depth-three scores intact.

### Isolated reader failures

The reader accepted the 32 exact single candidates and rejected the
96 negatives on the transfer panel. In 320 synthetic controls, at zero
shared boundary-marked bigrams it accepted all 16 wrong relations. At
two or more shared bigrams it rejected all the exact matches.

Eight authored place names, two relation pairs, two suffix conditions
and four candidate types give 128 additional scores.

| Relation | Subject | Exact accepted / 8 | Wrong relation accepted / 8 | Other negatives accepted / 16 |
|---|---|---:|---:|---:|
| ജില്ലാ കളക്ടർ | Name | 8 | 4 | 0 |
| ജില്ലാ കളക്ടർ | Name + ജില്ല | 0 | 0 | 0 |
| ആസ്ഥാനം | Name | 8 | 0 | 0 |
| ആസ്ഥാനം | Name + ജില്ല | 8 | 0 | 0 |

For four names the reader accepted `അഡീഷണൽ ജില്ലാ കളക്ടർ` for
`ജില്ലാ കളക്ടർ`. Adding the district suffix suppressed all eight
exact matches for that relation. These tests score proposals alone.
The delivery path checks the requested fields and replays the evidence.

### Notices and access control

[Malayalam notices](../unicode/malayalam_notices.py) use local captures
for a file, a download and a link. Queries for `കൊച്ചി` and `കോട്ടയം`
cite the original `കൊച്ചി` and `കോട്ടയം` bytes. Per method, the correct
passage ranked first in 14/16 answerable cases. All 16 answers cited
the source, four updates tracked the changed facts, four cases remained
ambiguous and ten required abstention. The 75 denial cases per profile
returned neither a value nor a citation.

Each profile has 8,448 transfer cases, 1,760 transfer denials, 299
earlier passage cases and 17 sets of 165 notices. Across 252,928
outcomes the 228,294 earlier controls were preserved. All 59,470
denials withheld both text and citation. Counts include repeated
profiles and authored fixtures. They measure regression coverage.

## AIS-1 replay and timing

[The epoch study](knowledge_study.py) rebuilds each live Malayalam
catalog and all three embedding spaces from the captured TSV bytes.
The host binds the tokenizer and frozen reader to the generation,
embedding order, plan baseline, registry head and selected revisions.
Admission pins bind the principal, organization, purpose, time, terms
and eligible rows. The host checks for mixed reads before planning,
holds its publication lease through the answer and rechecks authority.
Historical verification cannot serve a revoked row.

| Evidence | Epochs | Certificates |
|---|---:|---:|
| 19 profiles × 2 revisions × 16 questions × 4 serving modes | 38 | 2,432 lookups + 2,432 inferences + 2,432 release decisions |
| 3 seeds × 3 feature settings | 9 | 27 ledger stages + 9 checkpoints |
| Total | 47 | 7,332 |

The independent archive verifier rebuilds DER, scope digests and
certificates using the standard library. The [kernel tests](../../../bcir/tests/test_knowledge_epoch.py)
also check the selection envelope, signed plan statement, scheduling
certificate, measured fallback and search resumption across epochs.
The signing authority and the registry still make their own decisions.
Publication is local to one process.

For each question and mode, `--timings` executes the original and
bound readers on the same data. It alternates the first path by case
and reverses the order on the next revision. Both paths recompute the
proposal, check the same expected scores and replay before delivery.
The bound path also seals and checks the lookup. Ingest, scope creation,
post-delivery inference and action certificates and file output are
outside the timers. The measurements cannot establish hardware speedup.


## Reproduction

Start in BCIR with Modular-AI beside it. Keep all earlier studies in
`BCIR Model Training` and use fresh output directories.

```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-v1
python3 "$U/verify_unicode.py" --group knowledge-epoch
python3 "$U/verify_unicode.py" --group malayalam
python3 "$U/verify_unicode.py" --group malayalam-notices
python3 "$U/native_build.py" --profile "$P" --out build/malayalam-native
python3 "$U/verify_native.py" --built build/malayalam-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/malayalam-fits --malayalam
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-nineteen --malayalam
python3 "$S/thaana_lexical.py" "$A" build/malayalam-lexical.json --malayalam
python3 "$S/knowledge_study.py" "$A" build/uc9-nineteen build/malayalam-fits build/malayalam-epochs --timings build/epoch-timings.json
diff -rq "$A/bcir-uc9-malayalam/epochs" build/malayalam-epochs
python3 "$A/bcir-uc9-malayalam/verify.py" --bcir . --replay build/uc9-nineteen \
    --training build/malayalam-fits --lexical build/malayalam-lexical.json
```

Timings are indicative on an Intel Xeon Platinum 8573C guest with
a two-CPU quota and 8 GiB memory limit. Training used one CPU thread,
Python 3.12.14, PyTorch 2.8.0, NumPy 2.3.5 and safetensors 0.8.0.
Retrieval replay excludes timing and peak RSS. Exact weight replay
depends on CPU and numerical libraries.

**Next build — AIS-2 with Sinhala.** Preserve all nineteen controls.
Compare legality, cost, chosen plan and returned rows with the reference
before testing any faster path.
