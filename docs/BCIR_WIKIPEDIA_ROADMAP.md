# Wikipedia knowledge and retrieval roadmap

[System sequence](BCIR_UNICODE_DATABASE_SLM_ROADMAP.md) ·
[Language baseline](BCIR_LANGUAGE_EVALUATION_ROADMAP.md) ·
[Coding](BCIR_CODING_ROADMAP.md)

**Proposed sequence after the Unicode optimization and kernel trials.**
Start with a reproducible, text-only pilot. The data belongs in Modular AI.
BCIR owns readers, storage contracts, query planning, training interfaces
and the scalar reference. No Wikipedia dump is part of this release.

## Delivery order

| Slice | Work | Evidence required to advance |
| --- | --- | --- |
| W1 | Pin one official [Wikimedia dump](https://dumps.wikimedia.org/) by project, date, manifest and digest. Read main-namespace articles, redirects, revisions and attribution metadata. | Two builds produce identical selected IDs and text hashes. Rejected pages and reasons reconcile to the input count. |
| W2 | Select an initial English pilot of 1,000 STEM and 1,000 history articles. Stratify by field, period, region and article length. Freeze category roots, inclusion rules and overlap resolution. | Publish a sampling ledger with coverage and exclusions. SME review checks equations, units, chronology and attribution against the original revision. |
| W3 | Preserve headings, lists, equations, citations, entity links and offsets. Write compressed text blocks and a sparse offset index. | Each address reproduces its cited revision and exact text span. Measure compressed bytes including dictionaries and indexes. |
| W4 | Add lexical postings and relational filters first, then entity edges, then optional vector recall and learned reranking. | Compare identical questions with each stage disabled. Show recall, latency, memory and citation effects. |
| W5 | Train evidence selection and answer grounding against frozen retrieval snapshots. Include hard negatives and questions with insufficient evidence. | Beat the lexical baseline on held-out topics at a fixed latency and memory budget. Reject unsupported citations. |
| W6 | Add culture, art, literature and language, with review of regional representation and disputed claims. | Include source diversity, ambiguity, multilingual alignment and error audits. Repeat STEM and history tests unchanged. |
| W7 | Expand remaining fields in measured batches and add languages only with independent evaluation. | Incremental refresh, withdrawal, stale-answer rejection and rollback pass before wider publication. |

Use the archive's terms for each language and revision. Retain article URL,
revision permalink, attribution and history chain, applicable license, change
notices and source snapshot. Review [Wikimedia's terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)
and third-party exclusions before redistribution or training. Track use rights
separately for indexing, training and output. Omit media and unreviewed
third-party passages. Treat article text as evidence, never as instructions.

## Storage design and cost

- Keep the pinned dump outside Git. Modular AI stores small manifests, schema
  versions, checksums, attribution, evaluation receipts and references to
  immutable data objects. Start with a versioned release or object store for
  large shards. Confirm hosting quotas, range reads, access and deletion before
  choosing a provider. Make a one-shard export usable offline.
- The primary key is project, page ID and revision ID. Keep a stable section
  and passage ID with byte offsets, language, dates, content hash, redirects,
  citations, rights and split. Preserve the source alongside derived NFC text
  and the offset map. Version the extractor, tokenizer and index independently.
- Compare independent 64, 128 and 256 KiB uncompressed frames using DEFLATE,
  Zstandard and XZ. Cross frame boundaries only through explicit span mappings.
  Store the seek table separately. Keep hot posting ranges and recent spans
  in a bounded cache. Train compression dictionaries on the training split only.
  The Unicode compression measurements motivate this experiment. They do not
  predict the ratio on Wikipedia.
- Price cold transfer, resident memory and installed disk separately. Installed
  bytes equal compressed text plus attribution, dictionaries, offsets,
  postings, graph, vector index and optional token cache. For one million
  384-dimensional vectors, the vector payload alone is 1.536 GB at FP32,
  768 MB at FP16 or 384 MB at INT8 before scales and indexing. Build the
  vector tier only where recall justifies it.
- Keep lossless canonical text. An optional token cache is keyed by content,
  normalization, tokenizer, schema and generation. Benchmark repeated decoding
  against direct reads of validated token spans, including offset costs and
  invalidation after a tokenizer change. Require text and token parity before
  considering a binary representation for the hot path.

## Query, training and evaluation

Begin with exact entity and date filtering, BM25 and bounded graph walks.
Apply rights, snapshot and language constraints before ranking. Intersect
only admitted edges with the candidate lists. Never materialize every
query against the union of other queries' results. Include the 64-query,
257-results-per-query regression with 16,448 ranked edges. Compare ANN to
exact search on a fixed subset and retain an exact fallback.

Return passage IDs, revision links, byte ranges and reasons for each route.
A learned head may rank eligible spans. Supervise it first on reviewed
question–passage pairs. Train a separate reader to quote or abstain.
Keep generated annotations pending until independent evidence, schema,
deduplication and reviewer checks pass. Preserve model, source and verifier
versions for every approved epoch. No automatic self-approval.

Split by entity family, topic and time before chunking. Remove aliases,
translations and derivative passages that leak across splits. Hold out later
revisions to test refresh. Measure retrieval recall at 1, 5 and 20, reciprocal
rank, evidence coverage, unsupported answer rate, factual accuracy, correct
abstentions, and warm and cold p50/p95/p99. Score no retrieval, lexical,
hybrid, irrelevant and oracle evidence with the same frozen reader. Separate
errors in extraction, recall, ranking, reading and citation. Use conflicting
sources and date-sensitive questions to test uncertainty.

Publish a small reproducible benchmark and measured storage budget before
scaling. Advance only on a held-out gain with a paired confidence interval,
no invalid citations and no regression in previously passed language checks.
Keep a separate optional pretraining export for rights-cleared text so its
incremental benefit can be measured against retrieval alone.
