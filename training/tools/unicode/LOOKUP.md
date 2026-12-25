# SLM-2 · Lookup eligibility and pricing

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

## Reproduce

```bash
python3 training/tools/build_chunks.py --out build/training/chunks
python3 training/tools/catalog.py
python3 training/tools/plan_baseline.py --compare
python3 training/tools/unicode/verify_unicode.py --group legality
python3 training/tools/unicode/verify_unicode.py --group pricing
python3 training/tools/verify_database.py --require-native
python3 tools/testing/red_sweep.py --faults tools/testing/faults/training-lookup-legality.json
python3 tools/testing/red_sweep.py --faults tools/testing/faults/training-lookup-pricing.json
```

The [baseline](../../plans/baseline-v1.json) records `cool/hot` winners for
[seven requests](lookup_examples.py), four objectives and three host
profiles. Halving Q8 cost moves the Q8-only compiled host from reference
to Q8 on the 32 × 3,000 fixture. Dropping the thermal term changes the
cold-kernel fixture's hot winner. Both changes are detected.

**SLM-3 is next.** Prove global merge and fusion parity against an
independent exhaustive scan at 65,535, 65,536 and 65,537 rows, including
ties across shard boundaries. The small synthetic checks here establish
call counts and eligibility. DER replay, live networking, model projections
and hardware tuning remain separate work.
