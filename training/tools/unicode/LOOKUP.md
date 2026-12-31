# SLM-2 through SLM-5 · Hosted retrieval and replay

[The API](lookup.py) uses the [training planner](../plan.py) and the
[database registry](../db/sources.py). Keep a single verified snapshot
throughout a query. Only the request crosses the caller boundary. The
service owns the index, available kernels, authenticated identity, purpose
and monotonic policy clock. An in-process caller with arbitrary filesystem
access is outside this trust model.

## Reading one protected result

Run with `training/tools` on the Python path. This example uses the offline
source fixture. The unauthorized row would rank first without its mask.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from unicode import lookup
from unicode.lookup_examples import protected

with TemporaryDirectory() as root:
    index, request, _ = protected(Path(root))
    host = lookup.Host.loaded()
    print(lookup.explain(index, request, lookup.Objective.LATENCY, host))
    result = lookup.run(index, request, host=host)
    assert result.matches == ((0, 81),)
```

At trusted ingest, load the artifact-verified `search_chunks.EmbeddingSet`
and pass it to `Space.from_set(name, loaded, SourceSnapshot(catalog))`.
This reads the full source table once to confirm the embedding corpus
digest. Keep that operation separate from serving requests. Use
`Index.protected(catalog, spaces, Authority(registry, org, user, purpose, clock))`.
For public character data use `Index(snapshot, spaces, snapshot.digest)` with
the Unicode generation opened by `generation.open_generation`. Each packed
space carries the original ordered IDs, catalog fingerprint, generation and
provider stamp. The synthetic spaces exercise the API until UC-10 supplies
the Han sets.

Build a `LookupRequest` with the full generation digest, an ordered tuple
of `(space_name, Vector.encode(provider, text))` pairs, a positive `k`, and
the tuple of predicate terms. For protected data include the separate
`registry.admit` receipt for those terms and purpose. Use `want_text=True`
to seek records after ranking. Two spaces require `fusion="sum"` or
`fusion="cascade"` with an explicit positive integer breadth (default 1).
A cascade selects by A, then ranks survivors by B. Sum ranks the integer
sum over every admitted row. Ties always use the original row number.

## Guarantees and costs

- `candidates_for` returns four plans in declaration order. The [ten
  rules](../../TRAINING_LANGREF.md#71-legality-decided-first-and-never-from-a-measurement)
  run before cost. `explain` includes all refusals, scalars and twelve axes.
  `choose` minimizes over legal plans. `run` reconstructs its own selection.
- The service compares the current admission with the supplied receipt,
  including organization, user, purpose, catalog, registry generation,
  predicate and rows. It checks time and the registry before scoring and
  delivery. A newly empty admission returns no matches. Retrieval and
  approved learning require distinct receipts. A protected request cannot
  use Q8 even when all rows are currently visible.
- Q15 returns squared distances in ascending order. The native path supplies
  shard-local eligibility before ranking. The differential backend checks
  equality with Python. A public single-space Q8 view quantizes the Q15
  coordinates scaled by 1/32767, computes every dot product and filters
  afterward. Q8 returns descending scores. Exactness excludes it.
- Each scan rounds its own coordinate count up to units of 1,024 and pays
  for code bytes plus one byte per row for an explicit mask. Q8 pays to
  quantize and scan every row. Seek prices use the requested count and
  an upper bound of one file per returned record. Kernel setup is charged
  once. The differential verifier charges the admitted count per scan.
  Empty Q15 shards make no call. A multi-shard cascade prices each second
  shard using its maximum possible survivors before A runs. The result
  carries both the quote and the actual scan counts with a recomputed
  modeled price. Neither price predicts elapsed wall time.
- The Q8 factors start at 256. Compute adds
  `floor((128 × thermal + 64 × power) / 100)`. Memory adds
  `floor((128 × mem_pressure + 64 × contention) / 100)`. Costs on other
  axes stay unchanged. The default hot compute factor is 396. A pressure
  cannot legalize a refused plan or create a charge on a zero axis.

## Exact shard fusion

Use `LookupRequest.cascade(generation, q, k)` for the Track 1 breadth of
8. The ordinary constructor retains its original breadth of 1. For sum,
use `LookupRequest(generation, q, k, fusion="sum")`. Both require the same
ordered row IDs and corpus across spaces. The dimensions, quantized
query, provider and shard boundaries may differ. Let E be the eligible
global rows. Rank by the pair (squared integer distance, global row).

1. For every nonempty shard, the native path subtracts the shard base
   from the admitted IDs, asks `bcir_ai_q15_topk` for at most the local
   eligible count and adds the base back once. It validates count,
   bounds, membership, uniqueness, integer range and order. A row outside
   its local top k already has k better rows globally. A heap can therefore
   consume one local prefix at a time with O(k) retained global hits.
2. **Cascade** keeps the global top min(bk, |E|) by A. It partitions
   exactly those IDs on B's grid and returns the best k by B's distance.
   Reject bk above 1,024 before any call. A has no vote in B's tie order.
3. **Sum** adds both distances for each eligible ID before truncation.
   With distances A = (0, 25, 100) and B = (100, 25, 0), row 1 wins
   despite losing both individual top-1s. The native and differential
   paths join complete lists by ID. They refuse |E| above 1,024 even
   across many small shards. The reference streams the whole sum and
   can handle larger eligible sets. A sum retains the two spaces' raw
   units. Its scale depends on both dimensions and quantizers.

The reference visits the original packed rows directly. Its scan ledger
uses logical storage slices for pricing. The differential path compares
each merged ranking to that unsharded computation. An independent
[sorted oracle](fusion_checks.py) checks final answers from unpacked
vectors on all legal paths. It covers all 64 masks × 7 k values × 6
request variants, 68 cases at 65,535/65,536/65,537/131,073 rows, maximum
dimension and code endpoints, malformed kernel output and access revoked
between passes. The boundary cases include a denied perfect match, tied
rows across the split, empty shards, unequal grids and the 1,024/1,025
sum cutoff. [Nine injected defects](../../../tools/testing/faults/training-lookup-fusion.json)
exercise mask loss, offsets, ties, breadth, survivors, both sum errors,
the differential and revocation. The fusion group requires native support.

## Reproduce

```bash
python3 training/tools/build_chunks.py --out build/training/chunks
python3 training/tools/catalog.py
python3 training/tools/plan_baseline.py --compare
python3 training/tools/unicode/verify_unicode.py --group legality
python3 training/tools/unicode/verify_unicode.py --group pricing
python3 training/tools/unicode/verify_unicode.py --group fusion
python3 training/tools/verify_database.py --require-native
python3 tools/testing/red_sweep.py --faults tools/testing/faults/training-lookup-legality.json
python3 tools/testing/red_sweep.py --faults tools/testing/faults/training-lookup-pricing.json
python3 tools/testing/red_sweep.py --faults tools/testing/faults/training-lookup-fusion.json
```

The [baseline](../../plans/baseline-v1.json) records `cool/hot` winners for
[twelve requests](lookup_examples.py), four objectives and three host
profiles (288 choices including both environments). Halving Q8 cost moves the Q8-only compiled host from reference
to Q8 on the 32 × 3,000 fixture. Dropping the thermal term changes the
cold-kernel fixture's hot winner. Both changes are detected.

## Replay

Use [envelope.py](envelope.py) for any lookup consumed by training.
Pass the original request and supply the index, objective and host from
the trusted service. For example, in the protected fixture above use

```python
from unicode import envelope

result, der = envelope.record(index, request, host=host)
verified = envelope.replay(der, index, request, host=host)
assert verified.matches == result.matches
```

Keep the registry open throughout. Supply the original receipt even if
the service clock advances. The service regenerates the mask from current
authority, checks the validity interval and repeats admission through
delivery. Revocation prevents replay. The wire carries the receipt's
digest, never credentials or returned text. It includes predicates and
query values, so protect it like other query logs.

[LookupEnvelope](../../../bcir/asn1/BCIR-Unicode.asn1) adds an independent
root to arc 5. `unicode_record.decode_lookup` defaults to strict DER.
Replay accepts typed BER, for example an indefinite outer sequence,
through the same bounded reader. Re-encoding always emits canonical DER.

| Part | Meaning |
|---|---|
| Input address | SHA-256 over DER `LookupInputs`. Version 1 binds the snapshot, engine, catalog, ordered IDs, admitted rows, receipt if present, ordered spaces, request, objective, pressures, backend availability, cache status and pricing inputs. |
| Space | Name, provider, revision, dimension, shard size, SHA-256 over all signed little-endian Q15 codes at ingest, signed big-endian query pairs and optional projection pin. |
| Structured pins | SHA-256 over ASCII JSON with sorted keys, no spaces and finite numbers. IDs, masks, receipt and pricing each have their own pin. Pricing binds coefficients, axis order, objective weights and pressure factor. |
| Decision | All four ordered candidates, legality, refusals, twelve modeled charges and selected backend. Compare before executing. |
| Outcome | Realized scans, recalculated modeled charges and ranked global rows. Scores use eight big-endian bytes, unsigned integral Q15 distance or binary64 for Q8. Compare before delivery. Timings stay separate. |

An address identifies the inputs. It cannot authenticate a result. Replay
compares every field, including losing candidates and nonwinning set
changes. A host reproducing a recorded profile must supply equivalent
trusted capabilities. A changed price model or availability needs a new
record. The [wire and policy checks](envelope_checks.py) also exercise
two independent registry roots, the UC-8 record fixture, R24 and the C
structural reader. Persistent Han shards remain UC-10 work.

## Knowledge epochs

The opt-in [AIS-1 API](epoch_lookup.py) leaves every SLM-4 envelope
intact. The host calls `from_index` with the trusted tokenizer, plan
baseline and optional checkpoint digests. It binds the catalog,
ordered IDs, embedding descriptors, code buffers, any projection and,
for protected data, the current registry head and revision set.
The host passes the resulting epoch and execution scope to `Binding`.
`Publication` admits only readers of the active epoch. Publishing a
replacement compares the expected prior epoch and requires zero readers.

`Execution.record` checks the actual index and optional dependency
epochs before pricing. The receipt pairs the original DER with a
[detached certificate](../../../bcir/asn1/BCIR-Knowledge.asn1).
`Execution.replay` verifies both before returning a result. For protected
requests the certificate includes a digest of the complete admission,
including principal, organization, purpose, time, terms and ordered mask.
`Execution.ask` keeps the lease through selection, replay and the final
authority check. A changed head invalidates the execution even if the
vector bytes are identical.

`Binding.verify` checks historical integrity against independently trusted
inputs. It grants no access. `check_reads` compares epoch membership
only, so verify the input certificates against the expected artifacts,
scopes and admissions separately. An explicit migration names exactly
one old epoch and must also read the destination. Ordinary serving has
no migration override. The binding supplies neither a signature nor
cross-process synchronization.

## Query programs

AIS-2 compiles a hosted lookup as six dependent `GEM_DISPATCH`
claims. The [IR planner](../../../bcir/kbcir/query.py) receives column
data, calibrated units and the live admission. The [bridge](query_program.py)
compares every refusal rule, twelve-axis cost, eligible row and winner
with `plan.py`. A protected request obtains its mask from the registry.
The ordinary public catalog exposes diagnostic prices for refused
plans. Packed lookups give refusals a zero vector. In both cases only
legal candidates enter the weighted minimum, with declaration order
breaking ties.

| Dispatch | Operation |
|---|---|
| `resolve` | Bind the row universe and admission. Resolve posting keys, including prefixes and nulls. |
| `intersect` | Apply the conjunction of positive and negative postings. |
| `seek` | Restrict sorted integer columns by lower or upper bound. |
| `topk` | Score only eligible rows by signed Q15 squared distance. Break ties by absolute row number. |
| `fuse` | Merge shard prefixes, sum every eligible pair before truncating, or restrict the second scan to the first shortlist. |
| `fetch` | Return checked row handles. The owner rechecks the source grant before reading records and again before return. |

The [GEM+ implementation](../../../bcir/gem/query.py) verifies the
module, optimizes the dispatch path, schedules the phases, hydrates
a StreamPack and reopens the canonical DER. Both Python and the
[C executor](../../../runtime/c/bcir_ai_kernels.c) consume the decoded
commands. Kernel operands are borrowed for a single invocation.
The C ABI accepts spans supplied by the trusted host. Only the registry
can authorize reading source text. A supplied program must equal the
one prepared against the current facts. The issuer checks the epoch
and replays delivery after the reader has proposed its answer.

The exact solvers certify selection and placement of the six dispatches
under the declared hardware and policy. They make no claim about
elapsed time, Q8 execution, signed service deployment or the quality of
the reader. The [parity gate](query_checks.py) loads the original baseline,
rebuilds its 2,215 chunks, encodes a fixed query per public request with
lexical-hash-v1 and exercises the twelve packed fixtures. The latter
include provider and grant checks, mismatched shards, ties and different
sum and cascade limits. All winning backends in this baseline use Q15.
The frontier includes Q8 prices and refusals. Execution refuses a lossy
winner. See the [replay instructions](../slm/UC9_SINHALA.md#replay).

## Batched lookup

AIS-3 exposes [lookup_many](batch_lookup.py) for 1–64 exact requests
against one live index, epoch and pressure setting. Each member retains
its own predicates, admission, query vector, k, ranking and receipt.
The service rebuilds the AIS-2 inputs. It validates each plan before
dispatching any missing member. A [GEM batch](../../../bcir/gem/batch.py)
groups lanes by immutable packed matrix identity and provider metadata.
The native Q15 kernel visits each row with at least one eligible lane
once per compatible group and wave. It broadcasts each code only to
eligible lanes, sums contributions before top-k and breaks ties by
ascending row ID. A cascade's second pass uses its own sorted shortlist.

For a row of dimension `d` read by `r` lanes, each pays `2d/r` bytes
as an exact fraction. Sum charges across groups and waves. This ledger
counts packed payload touched by ranking. It excludes mask reads, scratch,
validation, proof generation and independent release replay. The DER
envelope retains the solo logical scans and cost so old evidence remains
comparable. A hit pays zero in the physical scan ledger.

The [bounded cache](../../../bcir/kbcir/query_cache.py) holds only row
IDs, distances and any cascade shortlist. Use one service-owned cache
per workload. Measure hits by replaying an observed address trace under
the same LRU capacity. For an observed hit fraction `p`, G22 prices
`probe + p × hit + (1 − p) × (scan + fill)`. Admit only when strictly
cheaper than `scan`. Unobserved branches bypass the cache. The study
counts 64 bytes for two digests, 12 per ranked handle and 4 per shortlist
ID. The counterfactual is a standalone packed scan, including the
bounded second pass for a cascade. The estimate does not predict wall
time or a miss's marginal cost inside an overlapping batch.

The key binds the knowledge epoch and DER lookup input digest. That
digest covers vectors, selection and the complete request admission.
The caller supplies no cache keys. The service checks current authority
before probing, fetches from the live source and rechecks before return.
Release replays the original lookup, including on a hit. Updated
admissions, a new tokenizer or a replacement epoch cannot inherit a hit.
See [the Thai replay](../slm/UC9_THAI.md) for measurements.

## Catalog joins

AIS-4 accepts two trusted immutable snapshots. Each side supplies one
index and a tuple of ordinary predicate terms. The catalog service binds
the generation. An untrusted caller cannot confer a shared generation
on two unrelated publications. The training oracle is [db.joins](../db/joins.py).
Its [lowering](join_lookup.py) projects immutable groups into
[K_BCIR](../../../bcir/kbcir/equijoin.py). [GEM](../../../bcir/gem/equijoin.py)
returns a bag ordered by the original left and right row ordinals.

```python
from db import joins
from unicode.join_lookup import lower
from bcir.gem import equijoin

a = joins.Side(snapshot, "numeric_num", ("script=Laoo",))
b = joins.Side(snapshot, "numeric_num", ("script=Thai",))
count = joins.cardinality(a, b)
assert count == 10
assert equijoin.execute(lower(a), lower(b), limit=count) == joins.execute(a, b)
```

Two measurements use the measured prefixes of `order.bin`. Other
compatible keys probe postings, including primary IDs and path indexes.
Join equality compares values of one declared type. A null never matches,
even another null. Duplicates contribute their full Cartesian product.
The cardinality is the sum of the products of per-value counts after
both selections. Unfiltered indexed counts come from the manifest.
A count can exceed the materialization ceiling of 1,048,576 pairs.
Both engines refuse a smaller caller budget before emitting any pair.

For protected facts, `ground` holds a knowledge lease and obtains
fresh admissions for each query. Two posting joins intersect subject
and relation with the actual ranked edges for each request. GEM shares
one membership set per matching key and probes only that request's
ranked rows, retaining their order. The pair budget bounds the input
edges here. A popular subject or relation never requires materializing
the Cartesian product with other members' rankings. An admitted row
ranked only for another request cannot enter this mask. A proposal
outside the mask is refused. The normal DER replay, conflict scan across
the full grant, citation and final authority checks still run. Returned
handles and traces remain internal to the service. The [Lao experiment](../slm/UC9_LAO.md)
records both eligible and released rows.

## Projection

[query_projection.py](query_projection.py) converts a pooled hidden
state to an ordinary request. At trusted ingest, bind the SHA-256 of the
canonical output-major BCIRQ8 artifact to `Space.projection_digest`.
The artifact carries its source generation and policy pins, provider,
width, group size, exponents and signed code bytes. It is a companion to
the generation. This keeps the existing Latin catalog digest stable and
avoids a circular dependency. Obtain the expected pins independently
of the artifact. Changing the projection changes the lookup address.

```python
from unicode import envelope, query_projection as qp

head = qp.load(raw, space, policy_digest)
request = qp.from_hidden(index, hidden, policy_digest, ((space.name, head),), 1,
                         admission=receipt)
result, der = envelope.record(index, request, host=host)
```

For a public catalog omit `admission`. For two spaces pass two ordered
heads with `fusion="sum"` or `fusion="cascade", breadth=8`. Each head
has one row per output dimension. BCIRQ8 groups must end within a row.
The service checks the current snapshot and policy, applies native
`q8_rows_dot`, L2 normalizes and runs `quantize_q15`. The request then
uses the same eligibility and exactness rules. A pin describes provenance,
so the service constructs projected requests itself. Accepting arbitrary
vectors from a client cannot prove how those vectors were computed.

The [L2 study](../slm/distill_projection.py) fits the head. Only the
frozen bytes and hidden vector cross into hosted lookup. The
[placement check](projection_checks.py) reconciles the runtime source
inventory against Git, permits the existing Unicode table accessor and
Q15 kernel declarations, implementation and test, and checks imports on
the hosted path. The decoder receives prepared tokens only.
[Results and reproduction](../slm/SLM45_RESULTS.md) distinguish arithmetic
parity from transfer to characters held out of training.

```bash
for group in envelope projection; do
  python3 training/tools/unicode/verify_unicode.py --group "$group"
  python3 tools/testing/red_sweep.py --faults "tools/testing/faults/training-lookup-$group.json"
done
```

## Offline passages

Use [documents.py](documents.py) for local UTF-8 prose and
[offline_rag.py](offline_rag.py) for three-field TSV. Both require
[validated registry captures](../../TRAINING_LANGREF.md#source-registry).
Only a trusted service constructs the reader and keeps the catalog,
authority and intermediate rankings. Give a client access to `ask`
only. A captured URL is inert.

With the repository root and `training/tools` on `PYTHONPATH`, a trusted
publisher can take these steps with a validated revision and live clock.

```python
from bcir.hosted.training.unicode_profiles import GREEK
from unicode import documents, lookup, offline_rag

captures = [offline_rag.Capture(source, object_id, captured_bytes)]
published = documents.publish(registry, org, captures, clock(), GREEK.generation)
authority = lookup.Authority(registry, org, user, "retrieve", clock)
reader = documents.Reader(published, authority)
answer = reader.ask("When does the Aurora ferry depart?")
if answer.status == "ambiguous":
    # Only after the caller supplies the qualifier.
    answer = reader.ask("When does the Aurora ferry depart?", qualifier="north")
```

- Each input must be a validated capture with searchable text. The local
  reader accepts up to 1 MiB per document and 4,096 bytes per passage.
  Oversized input, malformed UTF-8, control bytes outside TAB/CR/LF,
  digest differences and empty captures fail publication. The batch
  publishes through one compare-and-swap on the source registry.
- ASCII sentence punctuation, U+0589, U+10FB, Hebrew sof pasuq U+05C3,
  Arabic U+061B, U+061F and U+06D4, and Syriac U+0700–U+0702 delimit
  excerpts when followed by whitespace. U+060C separates terms within
  a passage. Retrieval, quoted order and source spans always use
  logical text. The display permutation and mirrored glyphs never
  replace the captured bytes. [Thaana notices](thaana_notices.py) keep
  short and long vowels distinct. Omitting sukun changes the search key.
  [NKo notices](nko_notices.py) match canonically reordered marks while
  retaining the original byte span. A missing tone, reversed digits or
  ASCII substitutes change the key. U+07F8 separates terms and U+07F9
  ends a segment before whitespace.
  [Devanagari notices](devanagari_notices.py) match `क़` and `क़` and cite
  the exact source spelling. Removing nukta or virama changes the key.
  Danda and double danda end segments before whitespace and stay in the citation.
  [Bengali notices](bengali_notices.py) match the two equivalent spellings
  of each split vowel and distinguish O from AU. U+09FD separates terms
  without ending a passage. Citations keep the captured vowel and nukta bytes.
  [Gurmukhi notices](gurmukhi_notices.py) match canonical nukta spellings
  and distinguish omitted addak or nukta and ASCII digit substitutions.
  U+0A76 separates terms within a sentence.
  [Gujarati notices](gujarati_notices.py) match reordered nukta and virama
  while citing the original bytes. They reject a missing nukta, O for
  candra O and ASCII digits for Gujarati digits. U+0AF0 separates terms
  without ending the sentence.
  [Odia notices](odia_notices.py) accept canonical vowel and nukta
  spellings and cite the original bytes. A missing nukta, O for AU or
  ASCII digits for Odia digits changes the query. The ISSHAR symbol and
  the six fractions remain literal terms.
  [Tamil notices](tamil_notices.py) match `ஔவை` to `ஔவை` and `கோவை` to
  `கோவை` while citing the original spelling. Dropping pulli or changing
  OO to O or Tamil digits to ASCII changes the query. The numeric signs
  and the rupee sign remain literal terms.
  [Telugu notices](telugu_notices.py) match `చైత్ర` to `చైత్ర` and
  `మైత్రి` to `మైత్రి` while citing the captured spelling. Omitting virama,
  changing AI to E or using ASCII digits changes the query. The seven
  fraction digits and the Tuumu sign remain distinct terms.
  [Kannada notices](kannada_notices.py) match `ಕೋಲಾರ` to `ಕೋಲಾರ`
  and `ಮೈಸೂರು` to `ಮೈಸೂರು` while citing the captured spelling.
  Changing OO to O, omitting virama or substituting ASCII digits
  changes the query.
  [Malayalam notices](malayalam_notices.py) match `കൊച്ചി` to `കൊച്ചി`
  and `കോട്ടയം` to `കോട്ടയം`. The citations preserve each split vowel
  and the original CRLF or LF. A missing virama, chillu substitution
  or ASCII room number changes the query.
  [Sinhala notices](sinhala_notices.py) match `කෝට්ටේ` to `කෝට්ටේ` and
  `කොළඹ` to `කොළඹ`. They distinguish short and long vowels, preserve
  the original captures and keep Lith and ASCII room numbers distinct.
  [Thai notices](thai_notices.py) recover the bytes of `กลุ่ม` from a
  query for `กลุ่ม`. They preserve tone, SARA AM and Thai digits.
  Blank lines and Markdown headings also delimit excerpts. A hard wrap can stay inside a
  passage. Offsets are zero-based, end-exclusive UTF-8 positions in the
  original bytes. The citation carries source, object, revision and digest.
  This is a simple prose splitter. Abbreviations, tables and code blocks
  can break unexpectedly.
- Unicode 17 NFC, full folding and UAX #29 word segmentation produce
  search terms. Between folded Armenian letters, the medial question
  mark U+055E drops out of the search key. The stored excerpt and byte
  interval retain the original spelling. Identifier skeletons never
  replace literal words. There is a small English and Greek stop list and alias
  table, with limited English suffix handling. Quoted phrases and the
  optional qualifier require consecutive folded words in order. For
  example, `"Point Harbor"` and `"Harbor Point"` are different constraints.
  Questions and qualifiers each have a 512-scalar limit.
- Lexical term hashes and signed character-bigram projections each use
  128 Q15 coordinates. The default hybrid adds exact squared distances.
  A source mask applies before ranking. After DER replay the reader also
  checks term support across **all admitted passages**, including any
  below k. This costs a linear scan on small local collections.
- `passage` returns a verbatim top-k excerpt. `ambiguous` means distinct
  eligible passages meet the constraints. Ask the caller for a qualifier
  and start a new request. Identical excerpts do not conflict. `abstain`
  covers missing evidence, no permitted rows and a supporting passage
  outside the ranking. Neither withheld outcome includes text or a
  citation. A policy change during replay invalidates the request.
- The DER digest certifies the ranked lookup. The question, literal
  constraints and post-replay decision are logged separately in the
  [evaluation](../slm/UC9_RESULTS.md). Word overlap supports passage
  discovery only. It cannot determine entailment or certify a generated
  answer. Source text stays data even when it contains instructions.
