# UC-9 Tibetan and AIS-5

The [Tibetan profile](../../UNICODE_LANGREF.md#1421-uc-9-tibetan) adds 211
records to the [Lao control](UC9_LAO.md). AIS-5 connects the native
Unicode engine to the existing scalar and learned tokenizers. This
experiment measures text processing, a small supervised routing task
and frozen-reader retrieval separately.

## Streaming execution

[The C implementation](../../../runtime/c/bcir_uc_text.c) accepts
borrowed, potentially empty chunks. Begin a stream with a validated
Unicode view, a prepared rank table, disjoint caller buffers and five
scratch words per unit of capacity. Feed in order and set `final` on
the last call. Only a successful final feed publishes lengths. On a
refusal discard all output and begin again. A chunk may end inside a
scalar, a CRLF pair, a combining sequence or a word.

1. The strict decoder feeds the original grapheme and word machines.
   Their coordinates are scalar and byte offsets into the original stream.
2. Fold CRLF and CR to LF. Flush pending NFC input at a safe starter.
   A class-zero character can still combine backwards or expand into
   nonstarters. Retain uncertain runs for the pinned UC-4 normalizer.
3. Feed normalized scalars into the other two boundary machines and
   emit byte IDs directly. No intermediate normalized UTF-8 string is
   required. Normalized byte offsets count bytes before merges.
4. At finalization reuse scratch for byte_bpe.v2 merges. Resolve the
   global merge order across both chunk and word boundaries. The
   initial IDs are provisional until this step.

`NativeTokenizer.encode` omits unused boundary and scalar buffers.
`NativeTokenizer.pipeline` retains the immutable input chunks and
returns normalized text, IDs and both pairs of boundary arrays.
`UnicodeRecordInterface.native_pipeline` checks the generation, admitted
characters and token payloads. Token feature reduction and provenance
still use the hosted SLM-1 record interface. Original spans can overlap
or occur out of order after normalization. See [the binding](record_profile.py).

The hosted adapter allows at most 65,536 chunks. Capacity counts include
end boundaries. On a space refusal, the adapter can retry with a larger
buffer up to the existing native limit. A successful pass visits the
input bytes once. Memory for global merges and requested outputs grows
with input size.

## Evidence

[Native differential tests](../unicode/text_checks.py) checked 100,170
NFC identities, every official grapheme and word break test, 40,244
distinct strings and 279,791 two-piece splits, plus byte-at-a-time
feeds. Both rank strategies and expansion on retry are covered. The
[sanitizer harness](../unicode/fuzz_text.c) compared 11,500 well-formed
and 8,500 malformed inputs against separate operations, then replayed
all 20,000 in tight buffers. It received 9,647 space refusals.

[The text study](text_study.py) recut the original 110 B1 documents
from the pinned Git revision and compared all 2,058,249 token IDs,
including the per-document little-endian digests. It also checked 156
TSV captures per profile. Across the 23 profiles,
1,998 captures were admitted and 1,590 were refused.
Each supported capture ran as one buffer and in 31-byte chunks.
The ledger retains IDs and digests of the original bytes, normalized
text, four sets of cuts and aligned features. Both implementations must
reject every out-of-inventory capture.

On this two-vCPU Linux host the median paired scalar-to-native time
ratio was 8.12× across the 1,998 admissions and 8.62× across the final
profile's 156 captures. Median times were 1,969 and 245 microseconds
across all admissions. Each pair times the Python-facing operations on
one resident buffer with resident tables and alternates execution order.
The scalar reference composes the existing public operations, including
their repeated normalization and validation. This observation excludes
startup, table construction, feature attribution, training and retrieval.
It does not establish an end-to-end speedup.

## Tibetan training

The cumulative catalog contains 6,668 records in 59 blocks. Its 76
parts have a 157,423-byte manifest. There are 4,996 observed joint
cells in a cross product of 16,849. The scalar tokenizer has 6,902 IDs.

For each seed the three width-32 models share 80 training pairs and
24 held-out pairs with disjoint scalar IDs. Each runs 64 full-batch
AdamW steps. Checkpoint resumption at step 32 and a second run of all
nine fits reproduce the saved weights.

| Record features | Seed 101 | 202 | 303 | Total / 72 | Excluding identity / 54 | Fields / 720 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 16 | 17 | 15 | 48 | 30 | 243 |
| Shuffled | 19 | 15 | 17 | 51 | 33 | 436 |
| Aligned | 21 | 23 | 21 | 65 | 47 | 718 |

The aligned arm gains 17 correct decisions over off. All arms get the
18 identity questions right. The split is fixed across seeds, some
reconstruction targets overlap input fields, and off has the smallest
primary-weight mean absolute error (0.1919 versus 0.2793 aligned).
These are small routing and reconstruction probes. The retrieval
reader uses separate frozen weights.

## Retrieval and joins

The 23 profiles cover 26 fact panels, earlier passage controls and
21 notice sets each. The run preserves 319,179 prior observations from
the 21 profiles pinned in the Lao archive. It computes 629 new Tibetan
observations on each of those profiles and the full Lao and Tibetan
runs, for 44,865 fresh observations. The total is 364,044, including
86,250 denial checks. Remove `--reuse-lao` for a fully fresh comparison.

| Tibetan mode, two revisions | First / 32 | In top three | Raw correct | Verified correct |
|---|---:|---:|---:|---:|
| Lexical | 0 | 30 | 26 | 30 |
| Dense | 0 | 32 | 28 | 32 |
| Structured | 32 | 32 | 28 | 32 |
| Hybrid | 32 | 32 | 28 | 32 |

Cases 0 and 7 have different subjects but identical lexical vectors.
The two requests share a ranking. Only case 0 has matching evidence
at depth three. Case 7 abstains and recovers at depth four. For each
64-member batch there are 63 lookup addresses. Replaying the two
passes through the calibration LRU yields 65 hits in 128 probes.
The cold batch probes all members before filling the cache. A warm
batch must reuse all 64 rankings and recheck every release.

Cases 8 and 9 have exact evidence but score below the reader threshold
of 0.5. The database releases the supported rows. A reader restricted
to exact role pairs still abstains on those rows. Keep the two outcomes
separate when checking the original inference digest. The district
controls also include 160 wrong-relation distractors across five scripts.
Even a high raw score cannot authorize a release without a role match.

Across 2,944 joined decisions the masked reader returned 2,530
supported answers. It abstained 368 times with evidence below the
threshold and 46 times without a matching ranked row. The underlying
64 questions and modes repeat across profiles and revisions.

The catalog experiment compares 30 keys across two target scopes.
The full catalog yields 20,910,561 pairs and the Thai scope 298,904
when summed over keys. The largest single result has 1,380,276 pairs.
A 207-row Tibetan selection against 6,668 rows can exceed the pair
budget. It splits the ordered left selection into disjoint code point
ranges, verifies each range and preserves global pair order. The
serving join intersects only the original ranked edges for each
question. The earlier 64 × 257 sparse regression remains in the
`equijoin` gate.

## Next build

[Bounded storage](../../UNICODE_LANGREF.md#1422-uc-9-hangul-storage)
now qualifies five tables for Hangul. Retain the current 23 generations, stable
row identities, the B1 document digests and all four boundary streams.
Compare end-to-end throughput and hardware-specific kernels separately
after Hangul. Keep a portable scalar path for each optimized operation.

## Reproduce

Use a fresh output directory, a full BCIR Git history for the original
B1 split, the hosted training dependencies and the sibling Modular-AI
training directory. The transfer controls, reader weights, B1 tokenizer
and B1 manifest are included in the study archive. Run from BCIR.

~~~sh
set -eu
U=training/tools/unicode
S=training/tools/slm
A="../Modular-AI/BCIR Model Training"
T="$A/bcir-uc9-tibetan"
B=build/ais5-tibetan
mkdir -p "$B"
P=latin-greek-cyrillic-armenian-georgian-hebrew-arabic-syriac-thaana-nko-devanagari-bengali-gurmukhi-gujarati-odia-tamil-telugu-kannada-malayalam-sinhala-thai-lao-tibetan-v1
for group in tibetan tibetan-notices knowledge-epoch query-program query-batch equijoin; do
    python3 "$U/verify_unicode.py" --group "$group"
done
python3 "$U/native_build.py" --profile "$P" --out "$B/native"
python3 "$U/verify_native.py" --built "$B/native"
python3 "$U/fuzz_text.py" --built "$B/native"
export PYTHONPATH=.:training/tools
export MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$S/rtl_prealign.py" "$B/fits" --tibetan
python3 "$S/hebrew_arabic_transfer.py" "$A" "$B/results" --tibetan --reuse-lao
python3 "$S/thaana_lexical.py" "$A" "$B/lexical.json" --tibetan
python3 "$S/knowledge_study.py" "$A" "$B/results" "$B/fits" "$B/epochs" --tibetan --timings "$B/epoch-timings.json"
python3 "$S/query_study.py" "$A" "$B/results" "$B/epochs" "$B/queries.json" --tibetan --timings "$B/query-timings.json"
python3 "$S/batch_study.py" "$A" "$B/results" "$B/epochs" "$B/batches.json" --tibetan --timings "$B/batch-timings.json"
python3 "$S/join_study.py" "$A" "$B/epochs" "$B/batches.json" "$B/joins.json" "$B/join-timings.json" --tibetan
python3 "$S/text_study.py" "$B/native" "$B/results" "$T/b1" "$B/text.json" "$B/text-timings.json"
python3 -B "$T/verify.py" --bcir . --training "$B/fits" --replay "$B/results" --lexical "$B/lexical.json"
diff -rq "$T/epochs" "$B/epochs"
for name in queries batches joins text; do
    cmp "$T/$name.json" "$B/$name.json"
done
~~~
