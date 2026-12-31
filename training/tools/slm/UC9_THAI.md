# UC-9 Thai and AIS-3 lookup batches

Thai adds 87 Unicode 17 records. The serving study compares 2,688
requests individually, in batches of 64 and with a warm result cache.
Every pass retains the same source evidence and release checks.

## Catalog

| Measurement | [Sinhala](UC9_SINHALA.md) | Thai |
|---|---:|---:|
| Generation | `g-a5bd0b5916e233e1` | `g-3c205ee96e659ad4` |
| Records | 6,287 | 6,374 |
| Blocks / parts | 56 / 72 | 57 / 73 |
| JSONL bytes | 5,897,017 | 5,974,650 |
| Manifest bytes | 151,167 | 152,818 |
| Joint statistics bytes | 81,351 | 82,065 |
| Populated / possible cells over 171 pairs | 4,770 / 15,913 | 4,831 / 16,223 |
| Locator bytes | 88,018 | 89,236 |
| DER bytes | 817,986 | 828,085 |
| Page counts | 4,096 + 2,191 | 4,096 + 2,278 |
| Spare slots / bytes | 1,905 / 230,590 | 1,818 / 220,491 |

The scalar vocabulary contains 6,602 IDs. The median of three warm opens
was 29.91 ms. Of the 87 assigned records, 86 have script Thai. The baht
sign is Common. DUCET yields 3,102 primary groups and 528 primary
ignorables. The [Thai gate](../unicode/thai_checks.py) pairs 46 letters
U+0E01–U+0E2E with five preposed vowels for 230 contextual contractions.
For each letter, three lower signs and four tones give 552 ordering
cases. Both canonical and reversed inputs are split at every UTF-8
byte. The NFC output of `ทุ่งสง` restores `ทุ่งสง` while retaining
the source byte ranges. SARA AM stays intact in NFC. Compatibility
normalization and UTS #46 expand it. Default segmentation does not
use a Thai dictionary.

## Small-model training

The [sampler](prealign_data.py) orders stable characters by the SHA-256
of their UTF-8. The 80 training pairs use 20 Thai letters, eight marks
and 20 Latin distractors. The 24 held-out pairs use six other letters,
U+0E47 and U+0E36 and six other distractors. The positive label requires
the same script and broad category. Each width-32 fit runs 64 full-batch
AdamW steps and checks resumption at step 32. Two independent sets of
nine fits reproduced every checkpoint byte.

| Features | Seed 101 | 202 | 303 | Total / 72 | Without identities / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 18 | 15 | 15 | 48 | 30 | 269 |
| Shuffled | 15 | 14 | 18 | 47 | 29 | 515 |
| Aligned | 21 | 23 | 20 | 64 | 46 | 718 |

| Features | Primary MAE | Secondary MAE | Tertiary MAE |
|---|---:|---:|---:|
| Off | 0.2250 | 0.5245 | 0.4313 |
| Shuffled | 0.2940 | 0.5083 | 0.3825 |
| Aligned | 0.2954 | 0.3751 | 0.3272 |

Aligned features improved routing for every seed. Five misses involved
two different Thai letters, three involved a mark. The primary error
was lowest with features off. The same 24 held-out items recur across
seeds. Several reconstruction targets are visible in the features.
These numbers measure routing and reconstruction on this split.

## Frozen reader

Each of 21 cumulative profiles evaluates 24 authored panels with a
fixed extractive reader. The Thai profile supports 16/16 Thai queries
through scalar features, up from 0/16 on its predecessors. The reader
already consumes decoded text. The new profile also retrieves the ten
Thai decimal digits in order with the Q15 script filter.

| Thai method | First / 32 | Top three / 32 | Raw switches / 16 | Verified switches / 16 | Median ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 32 | 16 | 16 | 23.39 |
| Bigram | 0 | 32 | 16 | 16 | 26.06 |
| Structured | 32 | 32 | 16 | 16 | 24.01 |
| Hybrid | 32 | 32 | 16 | 16 | 25.19 |

A switch requires correct answers before and after a revision. The
medians above time individual retrieval, reader and delivery on the
original path. The lexical and bigram methods rank a reversed tuple
first. Field-aware methods rank the supported row first. The separate
[depth study](thaana_lexical.py) covers 192 probes at k of 3, 4 and 8.
The [notices](../unicode/thai_notices.py) test literal digits, qualifiers,
tone, order and exact citations. Each method cites 16/16 answerable
notices, including four updates. Four cases require clarification
and ten require abstention.

Per profile there are 9,216 transfer cases, 1,920 transfer denials,
299 prior passage outcomes and nineteen sets of 165 notice outcomes.
The 305,970 observations include 278,820 previous controls. None of the
72,240 denials released an answer or citation. Counts include repeated
profiles. Across the technical passage panel the hybrid method still
cites 9/12 at depth three.

### Where the reader fails

The reader accepts all 32 exact single-row Thai proposals and rejects
96 standard alternatives. A harder district probe pairs `ผู้อำนวยการเขต`
with `ผู้ช่วยผู้อำนวยการเขต`. All eight wrong relations score above
threshold with bare names and again with `กรุงเทพมหานคร` appended.
The separate office-name comparison rejects 16/16 alternatives.
In a synthetic overlap probe, two shared leading characters reduce
exact acceptance from 16/16 to 0/16.

For the release check, each catalog contains only distractors. We score
the specific same-subject candidate from each eight-row structured
ranking. Of 96 such probes, 4 Malayalam, 7 Sinhala and 16 Thai wrong
relations clear the threshold. The exact support check withholds all
27 and the remaining 69 abstain. Both cache states agree. Keep this
test when changing the scorer. A high reader score alone cannot
authorize a factual answer.

## AIS-3 measurements

The [batch study](batch_study.py) starts from the [AIS-1 leases](knowledge_study.py)
and [AIS-2 programs](query_study.py). It reconstructs each request from
its original capture, compares Python batch to the solo oracle and
matches DER and detached certificates to the archived decisions.
Native width-one, cold batch and warm batch then compare ranks, integer
distances, records, raw scores and proposals, verified answers and
citations. Each trial holds the publication lease through release.
The calibration trace contains the 64 original addresses followed by
the 64 addresses from Python batching. A 64-entry LRU sees 64 hits
in 128 accesses. This is controlled repetition. It supplies no estimate
of real traffic.

For each epoch, 16 questions use four providers or combinations. All
48 rows are eligible. The dense and structured providers also serve
hybrid searches. The [service](../unicode/LOOKUP.md#batched-lookup)
charges a row once per active matrix and wave.

| Ranking path | Q15 calls | Row visits | Packed bytes | Cache hits |
|---|---:|---:|---:|---:|
| 64 solo | 80 | 3,840 | 983,040 | 0 |
| Cold batch | 3 | 144 | 36,864 | 0 |
| Warm batch | 0 | 0 | 0 | 64 |

Each lexical and hybrid request pays 768 bytes, and each dense and
structured request pays 384. The separate irregular-mask tests require
fractional charges. G22 compares a standalone 12,288-byte scan with
64 probe bytes, a 36-byte handle payload and a 1/2 miss probability.
The expected cost is 6,244 bytes. Hybrid scans cost 24,576 bytes and
the cache expectation is 12,388. These figures describe different
counterfactuals from the shared charges. They exclude proof, authority,
allocation, scoring and delivery work.

| Path | Broadcast ms | Lookup ms | Through release ms | Release p95 ms | Paired release change | Requests/s |
|---|---:|---:|---:|---:|---:|---:|
| solo | 4.94 | 480.16 | 1455.76 | 1592.08 | +0.00% | 46.6 |
| cold | 1.74 | 434.74 | 1417.70 | 1645.76 | -2.01% | 47.4 |
| warm | 0.00 | 357.74 | 1353.01 | 1522.08 | -7.66% | 50.7 |

The table reports median elapsed time per 64 requests across 42 serving
epochs. Broadcast includes the Python/C boundary. Lookup includes
planning, fetching records and sealing evidence. The final interval
starts before request construction and includes independent replay.
Release p95 uses nearest rank. The change is the median of per-epoch
percentage changes from solo. Throughput divides total queries by total
elapsed release time. The order places solo first on revision zero and
last on revision one. Warm always follows cold. The CPU run uses one
Torch thread on an Intel Xeon Platinum 8573C. Cold batching cut median
paired broadcast time by 64.19% and lookup time by 6.28%. It reduced
end-to-end time in 31/42 epochs. Cold p95 increased by 53.68 ms. Warm
reuse reduced paired lookup time by 24.31% and end-to-end time in all
42 epochs. These observations include host variation. This experiment
uses portable C and leaves host-specific assembly tuning for later.

A separate regression repeats 128 Malayalam and Sinhala lexical
queries at depths three and four. The earlier four-way ties still
exclude Malayalam cases 2 and 13 and Sinhala case 8 at depth three.
Depth four recovers them. The [batch gate](../unicode/batch_checks.py)
also covers partial overlap, empty admissions, duplicate inputs,
multiple shards, sum and reranking, time expiry, revocation and an
epoch change with identical vectors.

## Reproduce

Use the [Modular AI study](https://github.com/Mecca-Research/Modular-AI/tree/main/BCIR%20Model%20Training/bcir-uc9-thai)
beside BCIR with its earlier studies and the frozen SLM-6/7 reader.
Use the package versions and CPU configuration in `environment.json`
for exact checkpoint replay. Run these commands from the BCIR root
with fresh output directories.


```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-v1
python3 "$U/verify_unicode.py" --group query-program
python3 "$U/verify_unicode.py" --group query-batch
python3 "$U/verify_unicode.py" --group thai
python3 "$U/verify_unicode.py" --group thai-notices
python3 "$U/native_build.py" --profile "$P" --out build/thai-native
python3 "$U/verify_native.py" --built build/thai-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/thai-fits --thai
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-twenty-one --thai
python3 "$S/thaana_lexical.py" "$A" build/thai-lexical.json --thai
python3 "$S/knowledge_study.py" "$A" build/uc9-twenty-one build/thai-fits build/thai-epochs --thai --timings build/epoch-timings.json
python3 "$S/query_study.py" "$A" build/uc9-twenty-one build/thai-epochs build/queries.json --thai --timings build/query-timings.json
python3 "$S/batch_study.py" "$A" build/uc9-twenty-one build/thai-epochs build/batches.json --timings build/batch-timings.json
diff -rq build/thai-epochs "$A/bcir-uc9-thai/epochs"
cmp build/batches.json "$A/bcir-uc9-thai/batches.json"
cmp build/queries.json "$A/bcir-uc9-thai/queries.json"
python3 "$A/bcir-uc9-thai/verify.py" --bcir . --replay build/uc9-twenty-one \
    --training build/thai-fits --lexical build/thai-lexical.json
```
