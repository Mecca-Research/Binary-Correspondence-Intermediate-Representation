# UC-9 Armenian and Georgian

[Armenian](../../UNICODE_LANGREF.md#142-uc-9-armenian) and
[Georgian](../../UNICODE_LANGREF.md#143-uc-9-georgian) are separate
opt-in generations. The first covers all 16 Armenian questions. The
second adds all 16 Georgian questions and all 16 questions whose keys
combine Armenian, Georgian and Cyrillic lookalikes. The reader already
retrieves decoded UTF-8 on the older snapshots. Its answers, rankings,
scores and source spans stayed fixed across the five profiles.

## Catalog admission and cost

| Measure | Cyrillic control | Armenian | Georgian |
|---|---:|---:|---:|
| Generation | `g-e6f863f6a208ef3c` | `g-f3880c5e664f9ec5` | `g-a8643511088e25a6` |
| Assigned records | 3,308 | 3,399 | 3,573 |
| Blocks / parts | 26 / 34 | 27 / 35 | 30 / 38 |
| All data bytes | 4,414,858 | 4,535,179 | 4,769,650 |
| Canonical JSONL bytes | 3,116,610 | 3,201,919 | 3,368,418 |
| Catalog manifest bytes | 87,648 | 89,879 | 94,754 |
| Joint statistics bytes | 52,997 | 54,270 | 56,266 |
| Locator bytes | 46,312 | 47,586 | 50,022 |
| DER bytes | 428,074 | 439,033 | 460,328 |
| Remaining record slots | 788 | 697 | 523 |
| Remaining DER bytes | 620,502 | 609,543 | 588,248 |
| Observed / possible joint cells | 2,940 / 8,140 | 3,038 / 8,499 | 3,141 / 8,974 |
| Warm reopen median, ms | 34.78 | 35.74 | 54.15 |
| Scalar vocabulary IDs | 3,485 | 3,576 | 3,753 |

Joint counts cover all 171 pairs of indexed columns. The denominator
sums the products of the observed marginal cardinalities. Data bytes
include sidecars. Canonical JSONL sizes include line feeds. Each warm
reopen figure is the median of three reads with the DER cache populated.
These single-host measurements are indicative (class `wall`).

- The Armenian block adds 91 assigned rows. Its primary script filter
  selects 85,309 JSONL bytes on either new generation. The five remaining
  primary Armn characters, U+FB13–U+FB17, are in Alphabetic Presentation
  Forms. UC-11 owns the remaining block coverage.
- Georgian, Georgian Extended and Georgian Supplement add 88, 46 and
  40 assigned rows. The primary Geor selection includes all 173 Geor
  characters and 165,625 JSONL bytes. The other 874 bytes belong to
  U+10FB, a common paragraph separator with three script extensions.

The [checks](../unicode/armenian_georgian_checks.py) rederive each
prior row digest by block selection. They verify every ordinal, assigned
scalar, script join, case target, catalog projection, DER round trip,
posting list, sort order and joint count. Both native C/C++ builds read
all records and exercise normalization, segmentation, collation, IDNA,
security, tokenizer and registry parity.

U+0587 stays distinct from its two-letter equivalent in the NFC record
interface. Full folding expands it for retrieval. Full uppercase and
titlecase have different second letters. Georgian tests cover all 46
Mtavruli–Mkhedruli and 40 Asomtavruli–Nuskhuri case pairs and the
assignment gaps. The titlecase of a Mkhedruli letter remains Mkhedruli.

## Frozen transfer

The [runner](armenian_georgian_transfer.py) checks the [Cyrillic
archive](https://github.com/Mecca-Research/Modular-AI/tree/4cb14088c3bc6931662def0a591032bb2a94baa9/BCIR%20Model%20Training/bcir-uc9-cyrillic)
and its predecessors. It reproduces 2,320 historical outcomes on each
of the three older generations, including exact reader scores and DER
envelope digests. It also repeats the new panels on those controls.

| Query panel | Scalar coverage, Latin → Greek → Cyrillic → Armenian → Georgian | Lexical | Bigrams | Structured | Hybrid |
|---|---:|---:|---:|---:|---:|
| Latin | 16 → 16 → 16 → 16 → 16 | 16 | 16 | 16 | 16 |
| Greek | 0 → 16 → 16 → 16 → 16 | 14 | 16 | 16 | 16 |
| Cyrillic | 0 → 0 → 16 → 16 → 16 | 14 | 16 | 16 | 16 |
| Mixed | 0 → 0 → 16 → 16 → 16 | 15 | 16 | 16 | 16 |
| Armenian | 0 → 0 → 0 → 16 → 16 | 16 | 16 | 16 | 16 |
| Georgian | 0 → 0 → 0 → 0 → 16 | 14 | 16 | 16 | 16 |
| Lookalikes | 0 → 0 → 0 → 0 → 16 | 13 | 16 | 16 | 16 |

Each entry counts successes out of 16. Coverage requires the complete
normalized subject and relation to fit the record tokenizer. A switch
requires **both** source revisions to return their respective gold
values. The four retrieval columns report the independent selector that
matches both fields and replays the evidence. Eight other arms include
shuffled subjects, reversed fields, missing evidence and relevant rows
in different positions.

**The frozen reader missed two Armenian switches.** It scored 14/16 on
every ranked method, while the independent exact match returned 16/16.
The other panels had identical raw and verified switch counts. Cases
06 and 07 share the place name Vanadzor with different suffixes. On
both revisions the model abstained even when the correct row was the
only candidate. The same result appears on the old and new profiles.

### Why the reader abstained

On the exact row, the subject and relation each match their own field
perfectly. The folded strings `վանաձոր06` and `նավահանգիստ` also
share three of 19 distinct boundary-marked bigrams. The frozen reader
receives `[1, 3/19, 3/19, 1]`. A post-hoc test held the weights and
0.5 threshold fixed and changed only the two cross-field similarities.
It used the Latin control and all seven panels, including both revisions.

| Input change | Score on the four missed reads | Exact accepted | Negative controls accepted |
|---|---:|---:|---:|
| Original inputs | 0.235154 | 220/224 | 0/672 |
| Zero query subject against candidate relation | 0.988154 | 224/224 | 0/672 |
| Zero query relation against candidate subject | 0.623284 | 224/224 | 0/672 |
| Zero both cross-field inputs | 0.997389 | 224/224 | 0/672 |

The negative controls are reversed, shuffled and wrong-relation
singletons. The two cases differ only in their suffixes. This is one
failure pattern repeated across revisions. Keep the reader and its
threshold frozen. Before changing either feature, test independent
names with high within-query overlap and hard negatives that also share
bigrams. The Modular-AI companion includes the diagnostic script,
all observed decisions that changed and the original scores.

The three-script control permutes Armenian OH (U+0585), Georgian
LABIAL SIGN (U+10FF) and Cyrillic O (U+043E). The four spellings per
suffix have the same skeleton. Lookup retains all four literal keys.
Identifier verification rejects unsafe proposals regardless of their
model scores. The same-skeleton case is especially useful because lexical
retrieval missed three switches even with complete record coverage.

| Georgian generation, 32 reads per panel | Lexical | Bigrams | Structured | Hybrid |
|---|---:|---:|---:|---:|
| Armenian evidence first | 0 | 0 | 32 | 32 |
| Armenian median ms | 40.98 | 45.00 | 46.15 | 49.22 |
| Georgian evidence first | 0 | 0 | 32 | 32 |
| Georgian median ms | 40.10 | 40.80 | 39.42 | 48.07 |
| Lookalikes evidence first | 0 | 0 | 32 | 32 |
| Lookalikes median ms | 38.02 | 42.55 | 41.15 | 42.88 |

The timing includes retrieval, reading and replay. The same query
produced the Q15 vector `[-5525, -22283, 17325, 15700]` using the
SLM-5 Q8 weights throughout. Global and script-filtered results match
exhaustive scoring and replay. Armn and Geor each return zero matches
until admission, then ten. SLM-7 tables track the exact tokenizer and
generation and refuse substituted bindings. The 4→16→2 reader kept its
original digest throughout. These constructed panels measure replay
and coverage. They do not establish a general language gain.

## Offline notices and technical controls

[The notice fixtures](../unicode/armenian_georgian_notices.py) exercise
two revisions of file, download and saved-link captures per language.
There are 15 questions per revision, including a missing qualifier,
reversed quoted names, negation and one-letter substitutions from
Latin. [Passage retrieval](../unicode/LOOKUP.md#offline-passages)
recognizes U+0589 and U+10FB as boundaries before whitespace. A medial
Armenian question mark between folded letters drops out of the search
key. The quote and its offsets always refer to the original UTF-8.

| Language and provider | First | Cited | Ambiguous | Abstained | Revised facts |
|---|---:|---:|---:|---:|---:|
| Armenian lexical | 14/16 | 16/16 | 4/4 | 10/10 | 4/4 |
| Armenian bigrams | 12/16 | 16/16 | 4/4 | 10/10 | 4/4 |
| Armenian hybrid | 14/16 | 16/16 | 4/4 | 10/10 | 4/4 |
| Georgian lexical | 14/16 | 16/16 | 4/4 | 10/10 | 4/4 |
| Georgian bigrams | 14/16 | 16/16 | 4/4 | 10/10 | 4/4 |
| Georgian hybrid | 14/16 | 16/16 | 4/4 | 10/10 | 4/4 |

The older 223 technical passages still expose the gap between retrieving
and citing evidence. Hybrid retrieved 12/12 targets in three candidates
and cited 9/12. The other three requests ended in abstention.

Each generation produces 2,688 transfer cases and 560 transfer denials,
299 prior document outcomes and three sets of 165 notice outcomes.
Of 20,210 outcomes across five generations, 4,400 are ungranted, stale
or revoked requests. None released text or a citation. These repetitions under
different bindings measure consistency on the same questions.

## Reproduction and handoff

From BCIR, use the Modular-AI checkout above with all three baseline
directories present. Choose a fresh destination. The measured guest
used an AMD EPYC 9V74, Python 3.12.16 and CPU PyTorch 2.8.0. Keep
one thread and the compatibility setting from the earlier study.

```sh
MKL_CBWR=COMPATIBLE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=.:training/tools python3 training/tools/slm/armenian_georgian_transfer.py \
  "../Modular-AI/BCIR Model Training" build/uc9-five
```

**Next is UC-9 Hebrew and the right-to-left conformance work.** Preserve
all five controls. Pin the bidi and shaping inputs, verify logical byte
ranges separately from display order, and plan record partitioning
before crossing either DER bound. The Georgian generation leaves 523
slots and 588,248 bytes. Four-layer GQA remains the model recall baseline.
Decoder training and hardware optimization remain separate.
