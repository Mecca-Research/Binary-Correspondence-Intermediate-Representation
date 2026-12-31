# UC-9 Lao and AIS-4

The [Unicode profile](../../UNICODE_LANGREF.md#1420-uc-9-lao) adds 83
assigned Lao characters. The [join engine](../unicode/LOOKUP.md#catalog-joins)
produces exact pairs of row handles. The retrieval experiment uses those
pairs as a hard mask over the top three candidates, keeping the two
roles in a question separate.

## Catalog

| Measurement | Thai control | Lao |
|---|---:|---:|
| Rows | 6,374 | 6,457 |
| Blocks / parts | 57 / 73 | 58 / 74 |
| Distinct primary weights / primary ignorables | 3,102 / 528 | 3,166 / 535 |
| Joint cells occupied / possible | 4,831 / 16,223 | 4,893 / 16,535 |
| Manifest bytes | 152,818 | 154,475 |
| DER bytes | 828,085 | 837,326 |
| Free rows / bytes | 1,818 / 220,491 | 1,735 / 211,250 |

All rows in the new block have script `Laoo`. The scalar tokenizer
has 6,687 IDs. A Q15 digit query filtered to this script returns
U+0ED0 through U+0ED9 in order. Only the new profile covers all 16
Lao queries in the scalar feature table. The frozen reader already
sees decoded text on every profile.

## Training

Each seed trains three width-32 models on the same 80 pairs with 64
full-batch AdamW steps. Resuming from step 32 and rerunning all nine
fits reproduced the checkpoints. The 24 test pairs have no scalar IDs
in common with the training pairs. Reusing the split across seeds
measures sensitivity to initialization on one small task.

| Input | Seed 101 | 202 | 303 | Correct / 72 | Without identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 16 | 19 | 17 | 52 | 34 | 274 |
| Shuffled | 11 | 18 | 16 | 45 | 27 | 554 |
| Aligned | 24 | 21 | 22 | 67 | 49 | 717 |

Alignment gained 20.83 percentage points over off on the routing task.
Mean absolute primary, secondary and tertiary weight errors were
0.2321, 0.2676 and 0.3340 for aligned input. Feature-off had the lowest
primary error at 0.2208. The record targets overlap visible inputs,
which limits interpretation of reconstruction accuracy. The reader
uses separate frozen weights. These scores cannot establish Lao fluency.

## Transfer and controls

The run rebuilds catalog, scalar, feature and Q15 bindings on all
22 profiles. It executes all 25 panels plus document and timetable
tests for Thai and Lao. On the earlier 20 profiles, `--reuse-thai`
authenticates the Thai study and carries forward exactly 14,570
pre-Lao observations per profile, including their original clocks.
It checks the original captures and reruns all 629 Lao observations
on each one. The summary names those 20 profiles. Omit the option
to recompute the entire matrix.

| Source of evidence | Outcomes |
|---|---:|
| Reused, pinned to the Thai archive | 291,400 |
| Fresh Lao panels and notices on the first twenty profiles | 12,580 |
| Fresh full Thai and Lao profiles | 30,398 |
| Total | 334,378 |

The previous 21 profiles contribute 305,970 controls for comparison.
The Thai portion of those controls was re-executed. Across the whole
matrix, 79,090 policy denials released neither text nor citations.
All inference and timing results below use fresh observations.

### Lao target

Each arm sees 16 queries twice, with a new answer in revision two.
First and top-three counts use 32 rankings. A switch requires the
right answer on both revisions. Times are median milliseconds per
request through verified release.

| Arm | First | Top three | Raw switches | Verified switches | ms |
|---|---:|---:|---:|---:|---:|
| Lexical | 0 | 32 | 16 | 16 | 23.36 |
| Bigram | 0 | 32 | 16 | 16 | 24.28 |
| Structured | 32 | 32 | 16 | 16 | 22.94 |
| Hybrid | 32 | 32 | 16 | 16 | 28.05 |

The captures deliberately put reversed fields before the target.
Lexical bags and summed bigram features cannot distinguish those
two orders. Structured features preserve field positions. The
timetable probes separately cover canonical reordering, compatibility
spellings, native digits, phrase order, ambiguity and stale access.
These are controlled fixtures. No live place or timetable facts are asserted.

## Join evidence

The gate tries every ordered column pairing on the Lao and Thai
script selections. All 522 compatible combinations reproduce 806,335
nested-loop pairs, including ties, in the same order. The other 378
have different key types. Separate tests check two real persisted tables,
a null versus numeric zero, a literal index sentinel, cross-generation
operands and a 10-billion-pair count that exceeds the allocation ceiling.

The measured study joins each of the 30 keys to itself with two right
selections. The left side always contains 83 Lao rows. Both algorithms
must predict and reproduce the nested-loop sequence. The archive carries
the projected columns, row-pair digests and timings. Independent replay
rebuilds target postings from the projection and checks every digest.

| Right side | Pairs across 30 keys | Nested ms | Catalog ms | GEM ms | Lower + GEM ms | Count only ms |
|---|---:|---:|---:|---:|---:|---:|
| Thai script, 86 rows | 134,481 | 0.585 | 1.317 | 0.455 | 0.921 | 0.381 |
| Full table, 6,457 rows | 8,555,060 | 52.327 | 35.499 | 41.320 | 42.332 | 0.193 |

Each entry is the median across 30 distinct keys on one host run.
The nested loop starts with projected values. The catalog path includes
selection and counting. GEM starts with checked groups. Lower + GEM
includes selection and group construction. Count only uses the catalog.
Projection and operator times exclude disk reads and evidence hashing.

Lowering plus GEM beat the nested loop on 26 of 30 full-table keys
and only two of 30 smaller comparisons. The 1,048,576-pair budget
applies per join. A dense output can dominate even a cheap lookup.
Use count-only execution when possible and measure the crossover
before enabling cost-based dispatch.

### Serving and role masks

Across 44 serving epochs the experiment replays 2,816 requests through
the AIS-1 lease, AIS-2 query and AIS-3 batch paths. It verifies the
original address, top-three ranking, proposal fingerprint, release,
revision and cited bytes. Inside the lease two posting joins intersect
the subject and relation with the ranked edges for each request. A
separate regression checks both a shared subject and a shared relation
across 64 requests with 257 disjoint hits each. It preserves all 16,448
edges in rank order without emitting the 1,052,672 possible pairs.
The reader gets only the surviving rows. Each test question has one exact
support. This reduces proposals scored from 8,448 candidates to 2,816
in the masked path. The experiment also runs the full scoring path as
a control. It does not claim a threefold latency gain.

The district test uses eight names per panel and two pairs of
related roles, each with and without geographic context. The raw
control scores one wrong-relation candidate per question. A second
trial supplies all eight distractors to the ranked service. The
positive control restores the exact role while holding subjects fixed.

| Panel | Raw wrong relation accepted / 32 | Wrong rows after join | Exact rows eligible / 32 | Exact releases / 32 |
|---|---:|---:|---:|---:|
| Malayalam | 4 | 0 | 32 | 24 |
| Sinhala | 7 | 0 | 32 | 24 |
| Thai | 16 | 0 | 32 | 32 |
| Lao | 15 | 0 | 32 | 31 |

The previous verifier already blocked all unsupported releases. The
join excludes those rows before scoring. In positive trials every
eligible row reached the reader, which abstained 17 times, once in
Lao. This distinguishes retrieval coverage from reader recall.

A retained record contains the epoch digest, original lookup address,
eligible and selected row IDs, answer, envelope digest and citation.
The existing verifier checks for conflicts outside the shortlist and
rechecks authority after scoring. These records describe controlled
decisions. They carry no permission to publish facts or update weights.

## Next experiments

1. **Syntax supervision.** Keep scalar identity, canonical text and
   UCA weights separate. Primary equality can collapse different
   spellings and primary ignorables. Build a reviewed, licensed set of
   dependency edges with token spans, morphological tags and relations.
   Hold out whole documents and entity families. Compare a free head,
   a head supervised on parent and relation, and a hard support mask.
   Report attachment scores, exact spans, retrieval recall, calibration
   and abstentions. The current slots are supplied by fixtures.
2. **Retrieval over compressed sources.** Start with a small pinned
   Wikipedia revision sample, license and attribution ledger, article
   IDs, link targets and offsets in the decompressed bytes. Apply grants
   and time or revision predicates before scoring. Compare exact Q15
   retrieval with ANN plus exact reranking, then one and two bounded
   graph hops. Deduplicate revisits and reject cross-epoch edges. Measure
   recall at k, citation correctness, decompressed bytes, random reads,
   working set and cold and warm p50 and p95 latency on identical queries.
3. **Learning across discrete decisions.** Start with supervised routing
   and reward the marginal reduction in held-out loss from a retrieved
   span, charging for bytes and latency. Compare soft routing on a fixed
   authorized shortlist with a straight-through approximation and a
   policy gradient with a baseline. Measure bias against enumeration on
   small pools and report variance across seeds. Keep access control,
   revocation, conflict checks and exact release outside the estimator.
4. **Tagged updates.** Stage candidate triples separately from accepted
   revisions. Bind each to source bytes, model and policy versions and
   both parent and proposed epochs. Require schema constraints, verified
   spans, conflict tests and independent review or ground truth. Promote
   atomically, retain rollback and measure error by generation on a
   fixed human-labeled holdout. An answer cannot validate itself.
5. **Execution.** Next pair Tibetan with AIS-5 and check fused UTF-8,
   normalization, segmentation and token offsets. Add bounded sharding
   before Hangul. Then profile cache-line and page locality, join
   fan-out, decompression, ranking, verification and total release cost
   separately. Compare the scalar path with host-dispatched SIMD and
   fused kernels under identical output and authority checks. Test
   mapped binary records for repeated reads with explicit bounds and
   version checks. Direct access still requires validation. Defer
   UC-10 Han stroke work until these comparisons are stable.

## Reproduce

Use the [Modular AI study](https://github.com/Mecca-Research/Modular-AI/tree/main/BCIR%20Model%20Training/bcir-uc9-lao)
beside BCIR with its earlier studies and the frozen SLM-6/7 reader.
Use the package versions and CPU configuration in `environment.json`
for exact checkpoint replay. Run these commands from the BCIR root
with fresh output directories.


```sh
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-lao-v1
python3 "$U/verify_unicode.py" --group query-program
python3 "$U/verify_unicode.py" --group query-batch
python3 "$U/verify_unicode.py" --group equijoin
python3 "$U/verify_unicode.py" --group lao
python3 "$U/verify_unicode.py" --group lao-notices
python3 "$U/native_build.py" --profile "$P" --out build/lao-native
python3 "$U/verify_native.py" --built build/lao-native
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" build/lao-fits --lao
python3 "$S/hebrew_arabic_transfer.py" "$A" build/uc9-twenty-two --lao --reuse-thai
python3 "$S/thaana_lexical.py" "$A" build/lao-lexical.json --lao
python3 "$S/knowledge_study.py" "$A" build/uc9-twenty-two build/lao-fits build/lao-epochs --lao --timings build/epoch-timings.json
python3 "$S/query_study.py" "$A" build/uc9-twenty-two build/lao-epochs build/queries.json --lao --timings build/query-timings.json
python3 "$S/batch_study.py" "$A" build/uc9-twenty-two build/lao-epochs build/batches.json --lao --timings build/batch-timings.json
python3 "$S/join_study.py" "$A" build/lao-epochs build/batches.json build/joins.json build/join-timings.json
cmp build/joins.json "$A/bcir-uc9-lao/joins.json"
diff -rq build/lao-epochs "$A/bcir-uc9-lao/epochs"
cmp build/batches.json "$A/bcir-uc9-lao/batches.json"
cmp build/queries.json "$A/bcir-uc9-lao/queries.json"
python3 "$A/bcir-uc9-lao/verify.py" --bcir . --replay build/uc9-twenty-two \
    --training build/lao-fits --lexical build/lao-lexical.json
```
