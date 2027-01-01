# UC-9 Hangul

[Language contract](../../UNICODE_LANGREF.md#1423-uc-9-hangul) ·
[Build order](../../../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#4-model-selection-and-the-next-handoff)

This study adds the twenty-fourth language profile. It uses the exact
`hangul-storage-v1` publication and preserves the Latin default. The
five tables contain 18,291 records and span 1,991,206 DER bytes. The
236,444-byte database manifest holds 5,122 of 17,733 possible joint cells.
The Hangul additions comprise 11,172 modern syllables and 451 Jamo.

## Paired training

The five new blocks have no combining marks to serve as negatives.
Group syllables by their modern leading consonant. Order the 19 leading
Jamo by the SHA-256 of their UTF-8 spelling. Keep 14 for training and
five for evaluation. Each split balances open and closed syllables and
uses disjoint scalars. Pair each base with itself, its leading Jamo, a
Tibetan letter and a lowercase Latin letter. The first two pairs agree
on category and script. The Tibetan letter matches the category alone.
A positive label does not require learning the onset relation.

Train three width-32 models per seed on 80 pairs. All seeds share the
same 24 held-out pairs. In each cell the left count measures routing
out of 24 and the right counts correct record attributes out of 240.

| Seed | Aligned | Shuffled | Features off |
|---|---|---|---|
| 101 | 24 · 240 | 16 · 157 | 16 · 123 |
| 202 | 24 · 239 | 17 · 168 | 17 · 85 |
| 303 | 24 · 238 | 18 · 141 | 17 · 109 |

A second fit reproduced every checkpoint, ledger and prediction byte
for byte. The aligned arm got all 18 leading-Jamo pairs across seeds.
Shuffling left three correct and disabling features left five. This
small synthetic test measures the utility of Unicode metadata on a
target derived from those attributes. It cannot establish Korean
language proficiency or independent generalization over 72 samples.

## Retrieval and release

Eight city names use composed syllables in the source and conjoining
Jamo in the prompt. Two keys per city distinguish 16 questions. Each
revision supplies a new value. The frozen reader evaluates the same
ranked candidates across profiles. Compare rankings, scores, proposals,
release decisions and byte spans independently of the nine new fits.
Keep all quoted, ambiguous, denied and missing-evidence controls.

| Mode | First / 32 | In top three / 32 | Correct releases / 32 | Correct releases across 27 panels / 864 |
|---|---:|---:|---:|---:|
| Lexical | 0 | 26 | 26 | 806 |
| Dense | 0 | 32 | 32 | 864 |
| Structured | 32 | 32 | 32 | 864 |
| Hybrid | 32 | 32 | 32 | 864 |

The 32 trials are the same 16 questions at two revisions. All four
modes released zero incorrect answers. The broader panel includes
16 cases per mode in which the reader did not propose the correct
value even though evidence permitted a correct release. Keep the
raw proposals and the grounded outcomes separate.

The six Korean lexical misses came from cases 2, 10 and 11 at each
revision. Each shared a four-way tie with an earlier case. The depth
probes on Latin and Hangul recovered every answer at four and eight.
The comparison above retains the original depth of three. This also
exercises cache isolation. Cases (0, 2), (6, 10) and (3, 11) index
the same ranking within each pair. Only the first question in each
pair has a supported answer in the first three rows.

On a separate set of Korean district labels the frozen reader accepted
16 of 32 wrong-relation candidates. All 16 matched 구청장 against 부구청장.
The remaining 16 tested 구청 against 주민센터. Exact subject and relation
checks must run before an answer can cite a source.

## Paired system checks

* **AIS-1.** Bind nine training and 48 serving epochs. Check 3,072
  lookups against the original requests, answers and envelopes and
  independently verify 9,252 certificates.
* **AIS-2.** Replay 984 baseline decisions over 6,720 candidates.
  Recompute all 3,072 Korean Q15 rankings on the reference and native
  paths. Check 457 certified programs.
* **AIS-3.** Each of 48 batches has 64 requests and 61 distinct
  addresses. A cold batch reduces 80 provider calls and 3,840 row
  visits to three calls and 144 visits. A warm batch uses 64 hits.
  Compare every result, release and cost against the solo workload.
  Retain 128 earlier lexical controls and 192 district distractors.
* **AIS-4.** Of 3,072 masked decisions, 2,928 have support and 144
  abstain. All 32 Korean wrong-relation candidates are rejected,
  including all 16 that the unmasked reader would accept. The
  corresponding supported district requests all release correctly.
* **AIS-5.** Compare all 3,888 captured inputs on 24 profiles. Both
  paths reject 1,728 inputs outside the selected repertoire. Compare
  the other 2,160 whole and chunked inputs, all 2,058,249 B1 token IDs,
  and 399 families of 28 syllables in three representations. For each
  family check composed syllables, full Jamo and LV plus optional T
  both whole and one byte at a time. Require identical normalized text,
  token IDs and raw and normalized word and grapheme boundaries.

For AIS-4 the left side holds all 11,623 Hangul records. Compare 30
typed keys against 86 Thai records and the full 18,291-row catalog.
The largest product has 212,596,293 pairs. Twenty-five full-catalog
products exceed the 1,048,576-pair budget. Verify the complete lists
of matching rows in both implementations before expansion, sum the
products of their lengths, and check the over-budget refusals. Compare
all 18,880,764 emitted Thai-scope pairs to nested loops. On the full
catalog compare 9,182,688 emitted pairs across three eight-row windows
straddling syllable shard boundaries. These timings cover bounded
emission. Charging them for the full logical product would overstate
throughput.

## Replay scope

The Modular-AI folder `BCIR Model Training/bcir-uc9-hangul` contains
the fit ledgers, tensors, evidence, compiler receipt, original timings
and an independent verifier. The transfer run uses the pinned Tibetan
archive to retain prior observations on the first 22 profiles. It
rebuilds every generation, feature table, primary key and projection,
runs the new panel on all 24, and reruns all panels on Tibetan and
Hangul. Omit `--reuse-tibetan` to recompute the earlier observations.
Reused wall times are historical. Never pool them as fresh measurements.

## Next build

Capture cold and warm end-to-end measurements on these same 24
profiles and frozen requests. Report host capabilities, selected code,
threads, precision, peak memory, throughput and tail latency. Separate
catalog opening, normalization, projection, retrieval and release from
kernel-only timings. Check portable and optimized outputs against the
same references before selecting a dispatch policy or moving to Han.

## Reproduce

Use a fresh output directory, a full BCIR Git history for the original
B1 split, the hosted training dependencies and the sibling Modular-AI
training directory. The transfer controls, reader weights, B1 tokenizer
and B1 manifest are available in the sibling training directory. Run from BCIR.

~~~sh
set -eu
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
T="$A/bcir-uc9-hangul"
B=build/uc9-hangul
mkdir -p "$B"
P=hangul-storage-v1
for group in hangul-storage hangul hangul-notices knowledge-epoch query-program query-batch equijoin; do
    python3 "$U/verify_unicode.py" --group "$group"
done
python3 "$U/native_build.py" --profile "$P" --out "$B/native"
python3 "$U/verify_native.py" --built "$B/native"
python3 "$U/fuzz_text.py" --built "$B/native"
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" "$B/fits" --hangul
python3 "$S/hebrew_arabic_transfer.py" "$A" "$B/results" --hangul --reuse-tibetan
python3 "$S/thaana_lexical.py" "$A" "$B/lexical.json" --hangul
python3 "$S/knowledge_study.py" "$A" "$B/results" "$B/fits" "$B/epochs" --hangul --timings "$B/epoch-timings.json"
python3 "$S/query_study.py" "$A" "$B/results" "$B/epochs" "$B/queries.json" --hangul --timings "$B/query-timings.json"
python3 "$S/batch_study.py" "$A" "$B/results" "$B/epochs" "$B/batches.json" --hangul --timings "$B/batch-timings.json"
python3 "$S/join_study.py" "$A" "$B/epochs" "$B/batches.json" "$B/joins.json" "$B/join-timings.json" --hangul
python3 "$S/text_study.py" "$B/native" "$B/results" "$T/b1" "$B/text.json" "$B/text-timings.json"
python3 -B "$T/verify.py" --bcir . --training "$B/fits" --replay "$B/results" --lexical "$B/lexical.json"
diff -rq "$T/epochs" "$B/epochs"
for name in queries batches joins text; do
    cmp "$T/$name.json" "$B/$name.json"
done
~~~
