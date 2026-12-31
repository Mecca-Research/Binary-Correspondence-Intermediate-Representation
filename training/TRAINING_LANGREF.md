# BCIR Training Rail Language Reference — v1.0.0 (normative)

The `training/` tree is a **corpus that is also a database**. It holds teaching
material about compilers, systems and machine learning; it indexes that material
as a typed, planned, content-addressed table; and it exposes both a relational
surface and a vector-retrieval surface over the same rows, priced on BCIR's own
twelve cost axes.

This document is the reference for the table, the query surface, the artifact
formats, and the machine-learning rails built on them. It covers the system as it
stands after PR #782, and records what preceded it.

> **Source-of-truth rule.** The formats, grammars, laws and defaults in this
> document are normative. The Python under `training/tools/` is the **executable
> conformance oracle** for them — it must agree with this document, never
> override it. Where the two disagree, this document is the defect report and the
> code is the thing to fix. `training/tools/verify_langref.py` reconciles the two
> mechanically, so the pairing is checked rather than asserted
> (`docs/security/laws.md` L15 — a mirror list will drift).
>
> Two things are deliberately **not** here. Counts of rows, subjects, files and
> tests live in generated output, never in prose — a number written beside the
> code that produces it is a number that will disagree with it. And durations live
> in `build/training/perf/`, host-local, because a millisecond is a statement about
> a machine (§15).

---

## 0. Stance

The training rail answers one question the rest of BCIR does not: **what does the
system know, and can it show its work?** Everything else follows from taking that
literally.

- **A subject teaches what a gate can check.** Prose that no tool verifies is not
  corpus material; it is a claim. Every tier below is defined by what verifies it.
- **Legality before cost, as everywhere in BCIR.** A query plan is refused by a
  structural rule or it is priced — never priced into legality (§7).
- **An artifact is named by its content, not by when it was written.** Two hosts
  building the same corpus produce the same bytes, or the build is wrong (§14).
- **A wrong answer must be impossible to reach quietly.** Where a cheaper path
  exists, it is taken only when a checked property says it returns the identical
  rows; otherwise the expensive path runs.

The rail is *above* BCIR's kernels and reuses them rather than reinventing them:
retrieval scores through `bcir_ai_q15_topk`, the lossy view quantizes through
`bcir_ai_quantize_q8_f64`, and query plans are priced with `bcir.kbcir.cost`'s
twelve-axis `CostVector`. Nothing in `training/` is a second convention for
something BCIR already specifies.

---

## 1. What was here before

Before PR #768 the tree held `llvm-training/`: a twenty-chapter LLVM IR
curriculum (`00-foundations` … `19-hardware-aware`) with worked examples,
exercises, an autograder, invalid-example tripwires, opt-diff goldens and a CMake
aggregate gate. It was **prose and fixtures only** — there was no `training/`
directory, no chunk format, no vectors, no catalog, no planner, and no tool under
`training/tools/`.

That curriculum is not superseded. It moved to `training/llvm/` in PR #769 and
remains the largest single subject, with its own gates still running (§15). What
PR #768 onward added is everything *around* it: a corpus contract that other
subjects can satisfy, and the database and ML rails described here.

---

## 2. The three tiers

`training/CORPUS_STANDARD.md` is the contract; this is its normative summary.

| Tier | Artifact | What it is | What checks it |
|---|---|---|---|
| 1 | Markdown under `training/<subject>/` | prose a person reads | the subject's own gates |
| 2 | `*.chunks.jsonl` + embedding sets | retrievable, attributed passages | `verify_database`, `verify_embeddings`, `verify_retrieval` |
| 3 | distillation records | question/answer pairs whose answers come from tools | `verify_corpus_records`, `verify_training_export` |

**Tier 2 is derived, never authored.** A chunk is produced from a Tier-1 document
by `build_chunks.py`; editing a chunk file by hand is a defect, because its
`source_sha256` and `span` bind it to bytes it no longer describes.

**Tier 3 answers come from verifiers, not from opinion.** The five record kinds
are `exercise`, `repair`, `prediction`, `claim` and `review`. `claim` and `review`
are the load-bearing ones: their answers are lines of real tool output and pinned
verdicts — *including verdicts that refuse to conclude*, because a corpus that
only ever trains on confident answers teaches confidence.

---

## 3. The declared table

The chunk table is declared once in `training/tools/schema.py`. Every tool reads columns
through it; none may invent a column, a type, or a filterability rule of its own.

### 3.1 Roles

A column's **role** decides what may be done to it, and is the only thing that
decides it:

| Role | Meaning | Filterable by | Orderable |
|---|---|---|---|
| `key` | the row's identity | nothing | no |
| `indexed` | an inverted index exists | `eq`, `ne`, `in`, `isnull`, `notnull` | yes (by value, then row) |
| `path` | a filesystem path, prefix-searchable | `eq`, `ne`, `in`, `prefix`, `isnull`, `notnull` | no |
| `numeric` | a measurement, packed and zone-mapped | `lt`, `le`, `gt`, `ge`, `isnull`, `notnull` | yes (sorted index) |
| `text` | free text carried for display | **nothing** | no |
| `structural` | provenance and format fields | nothing | no |

The `Filterable by` column is not prose: `verify_langref.py` reads it and probes
each operator against a column of each role, so a cell that stops matching what
the code accepts is a gate failure rather than a paragraph nobody rereads.

A predicate against a `text` column is **refused**, loudly. This is deliberate:
the alternative — accepting it and scanning — turns a typo into a slow correct
answer today and a silently wrong one after the next schema change.

### 3.2 Columns

| Column | Type | Role | Required | Nullable | Domain / minimum |
|---|---|---|---|---|---|
| `schema` | string | structural | yes | no | `bcir-training/chunk/v1` |
| `chunk_id` | string | key | yes | no | — |
| `corpus` | string | structural | yes | no | `training` |
| `subject` | string | indexed | yes | no | — |
| `source_path` | string | path | yes | no | — |
| `source_sha256` | string | structural | yes | no | — |
| `span` | object | structural | yes | no | — |
| `heading_trail` | array | text | yes | no | — |
| `title` | string | text | yes | no | — |
| `kind` | string | indexed | yes | no | `prose`, `code`, `mixed`, `table` |
| `language` | string | indexed | **no** | **yes** | — |
| `text` | string | text | yes | no | — |
| `char_count` | integer | numeric | yes | no | ≥ 1 |
| `token_estimate` | integer | numeric | yes | no | ≥ 1 |
| `embedding` | array | structural | yes | yes | — |
| `embedding_spec` | object | structural | yes | no | — |
| `provenance` | object | structural | yes | no | — |
| `verified_by` | array | structural | yes | no | — |

### 3.3 Constraints

Three constraint kinds, all checked at build and all refusals rather than
coercions:

1. **Type.** A value of the wrong JSON type is refused. It is *not* read as
   absent — that conflation let a measurement that was a string be counted as an
   unmeasured row, which is a wrong number reported with exit 0.
2. **NOT NULL.** `required` says the key must be present; `nullable` says whether
   `null` is an admissible value. `language` is the only column that is optional
   and nullable, because not every passage is in a language.
3. **Domain.** Where a column declares a domain, a value outside it is refused.
   The domain is stated once, here and in `schema.py`, and the JSON Schema under
   `training/schema/chunk-v1.json` must agree — a drift between the Python domain
   and the JSON enum is itself a gated defect.

---

## 4. Physical layout

### 4.1 The catalog directory

A catalog directory holds a pointer and a set of immutable publications:

```
build/training/catalog/
  CURRENT              the publication id currently readable
  sets/<publication>/  one complete, immutable set of artifacts
    catalog.json       manifest: schema, files, statistics, parts, zone maps
    postings.json      inverted index, per indexed column
    ids.txt            the key column, one per line, in row order
    locator.bin        where each row's bytes are, for late materialization
    numeric.bin        packed measurement columns
    order.bin          a sorted index per measurement column
```

`catalog.json` declares `schema = "bcir-training/catalog/v4"`.

### 4.2 Binary formats

All three binaries are little-endian by contract, and a reader on a big-endian
host byte-swaps on load. All are row-major in **catalog row order** (§4.3).

| File | Record | Bytes | Meaning |
|---|---|---|---|
| `locator.bin` | `<HQI` | 14 | file index (u16), byte offset (u64), byte length (u32) |
| `numeric.bin` | `<q` | 8 | one measurement, two's-complement signed |
| `order.bin` | `<I` | 4 | a row number |

- **`numeric.bin` null sentinel** is `NUMERIC_NULL` = `-(2**63)`. It is a sentinel,
  not a value: no comparison admits it, and it is not a minimum.
- **`order.bin`** stores, per measurement column, the measured rows first in
  ascending `(value, row)` order and then the unmeasured rows in row order. The
  split point is that column's own `count` in the statistics, so the index needs
  no length of its own to disagree with. A row number must fit in `u32`, so
  `MAX_INDEXABLE_ROWS` caps a catalog at `2**32 - 1` rows.
- **`postings.json`** maps value → ascending row list, per indexed column. Rows
  carrying no value for an indexed column are listed under the reserved key
  `"\0null"`, which cannot collide with a real value because a NUL cannot appear
  in one.

### 4.3 Schema registry

Every artifact the rail writes declares its schema in its own first field. The
identifiers are the compatibility surface: a consumer reads the identifier before
it reads anything else, and refuses what it does not know.

| Identifier | Artifact |
|---|---|
| `bcir-training/chunk/v1` | a Tier-2 chunk record |
| `bcir-training/catalog/v4` | the catalog manifest |
| `bcir-training/table-catalog/v1` | non-chunk manifest; explicit table required on build and load |
| `bcir-training/embedding-set/v1` | an embedding set manifest |
| `bcir-training/generation/v1` | a generation manifest |
| `bcir-training/distill/v1` | a Tier-3 distillation record |
| `bcir-training/eval-query/v1` | a judged retrieval query |
| `bcir-training/eval-set/v1` | a judged retrieval query set |
| `bcir-training/index-memory/v1` | an index-backed concept memory |
| `bcir-training/export/v1` | an export into BCIR's training stack |
| `bcir-training/plan-baseline/v1` | recorded planner decisions |
| `bcir-training/perf-suite/v1` | a recorded performance report |

A version is bumped when a reader that understood the old identifier would
misread the new bytes — never for an addition a reader may ignore. `catalog/v4`
is at v4 for that reason: the statistics, zone maps and sorted index each changed
what a reader must understand.

For [Unicode tables](UNICODE_LANGREF.md), the table manifest binds the
row schema, license and SHA-256 of the ordered declaration. It reuses the
v4 sidecar formats. The primary key is a required nonempty single-line
string, unique across files. The declared path drives prefix selection.
A loader with no table requests chunks and must refuse either Unicode table.
A catalog publication alone is neither a generation nor an embedding set.

By default, table catalogs sort by primary key (the fixed-width block IDs).
An explicit `order_by` must name a required, non-null numeric column.
The [character table](UNICODE_LANGREF.md#5-character-table-and-ordered-catalog)
declares `code_point`; `record_id` remains the reverse-lookup key. Sort each
file by the declared order and require strict increase throughout, including
across files. Bind the order and any extra constraints into the declaration
digest. This preserves existing chunk and block identities and prevents a
reader using lexical key order from opening the character set.

### 4.4 Row order

**The** row order of the corpus is `catalog.row_sort_key`, and it is imported by
every writer rather than re-derived. Row *i* of an embedding set must be row *i*
of the catalog: that is what lets a ranked row number become bytes on disk with
no lookup. Two writers arriving at the same order by two independent rules is not
agreement; it is a coincidence waiting to end.

A reader **checks that binding where a row number crosses between the two
artifacts, and only there**. Two places do: `--where`, which resolves row numbers
against the catalog and then ranks the embedding set's rows by them, and
`--materialize seek`, which takes a ranked row number and fetches that row of the
catalog. Neither cardinality nor `embed_chunks.corpus_digest` can carry the check
— a `source_path` re-sort leaves the row count identical and the digest, which
sorts by `chunk_id`, blind — so the ids in order are compared. A ranking that
joins nothing by position (`--materialize full`, which reads chunk records by
`chunk_id`) is correct over any catalog and is **not** refused: a bound belongs
where the resource commits (L3), and one asserted earlier refuses correct queries
as readily as it catches wrong ones.

### 4.5 Parts

Rows are grouped into **parts** of at most `MAX_BLOCK_ROWS = 128` rows. A part is
the unit of three separate things:

- **zone maps** — per part, per measurement column, a `{count, min, max, nulls, sum}`
  summary that lets a range predicate rule the part out without reading a row. The
  five fields are produced by `catalog.numeric_summary`, the same function that
  summarises the whole corpus, so a part cannot summarise its rows by a different
  rule than the catalog summarises all of them (`docs/security/laws.md` L14).
  `nulls` is load-bearing rather than informational: a part wholly inside the
  interval settles as `all` only when it holds no unmeasured row, because a
  comparison is existential (§5.5);
- **incremental rebuild** — the unit of "what changed" (§11);
- **the containment rule** — a part's rows are contiguous in row order.

Parts are bounded by row count and **not** by subject. Subject-shaped parts made
the zone map useless on the one column that mattered, because a subject spans the
whole measurement range.

---

## 5. The predicate language

A predicate is `column <op> value`. A selection is a **conjunction** of
predicates, resolved against the catalog.

### 5.1 Declared scope

A conjunction of `column op value` terms, and nothing else. **No disjunction
across columns, no arithmetic, no user expressions.** The boundary is declared so
that the answer to the next soundness question is to point at it, rather than to
add an expression evaluator nobody asked for.

`BETWEEN` is not an operator because it does not need to be: two comparisons on
one column intersect to the same interval.

### 5.2 Operators

Ten, and the gate asserts that every one of them is exercised (§15):

| Operator | Spelling | Applies to | Meaning |
|---|---|---|---|
| `eq` | `=` | `indexed`, `path` | equal |
| `ne` | `!=` | `indexed`, `path` | **complement** — see §5.5 |
| `in` | `=a,b,c` | `indexed`, `path` | any of |
| `prefix` | `^=` | `path` | starts with — see §5.6 |
| `lt` `le` `gt` `ge` | `<` `<=` `>` `>=` | `numeric` | existential comparison — see §5.5 |
| `isnull` | `!=?` | `indexed`, `path`, `numeric` | carries no value |
| `notnull` | `=?` | `indexed`, `path`, `numeric` | carries some value |

`Applies to` is the transpose of §3.1's `Filterable by`, and the gate reconciles
both against the same probe, so the two tables cannot drift apart or away from
the code.

The parse takes the **leftmost** spelling and, at that position, the **longest**.
Scanning in table order would read `title=a!=b` as `!=` with the column `title=a`,
which is a confusing error where `title = "a!=b"` is the answer.

**A measurement has no equality operator.** `char_count=500` is refused, and so is
`char_count!=500`. Equality here is a posting-list lookup, and a measurement
column carries no inverted index — it carries a packed column, a zone map and a
sorted index, none of which answer "which rows hold exactly this value" by lookup.
Accepting the term and scanning for it would be the `text`-column mistake spelled
on another role: a typo that returns a slow correct answer today and a wrong one
after the next layout change. The interval is the spelling that exists:
`char_count>=500 AND char_count<=500` admits exactly the rows `=` would, and §6
prices it exactly.

### 5.3 Values and quoting

A value may be wrapped in double quotes so it can contain characters the grammar
would otherwise read as syntax — above all the comma that separates a set.

- Inside quotes, `\"` is a quote and `\\` is a backslash. **Those are the only two
  escapes**; a backslash before anything else is refused rather than dropped.
- A value is quoted **whole or not at all**: a quote is syntax only as the first
  character, the matching close quote must be the last character, and a quote
  anywhere inside an unquoted value is refused.

The alternative — quotes significant wherever they appear, as a shell reads them —
makes `title=say "hi"` silently ask about `say hi`. That is the same silent
misreading the comma rule exists to remove, spelled with a different character.

A measurement is compared against an integer in ASCII digits and nothing else.
Python's own `int()` accepts PEP 515 underscores and Unicode digits; a wire
grammar must not.

### 5.4 Presence

`?` is reserved on **every** filterable column as the right-hand side meaning "a
value, any value": `column=?` is SQL's `IS NOT NULL` and `column!=?` is `IS NULL`.
It is reserved everywhere rather than only where nothing could collide, so the
grammar answers the same question the same way on every column
(`docs/security/laws.md` L12). The cost is stated rather than hidden: a column
holding the literal string `?` cannot be matched by equality.

### 5.5 Two declared divergences from SQL

Both are about rows that carry no value, and both are gated so neither can drift
into the other.

**A comparison is existential.** A row with no measurement satisfies neither
`char_count >= 500` nor `char_count < 500`, so the two do **not** partition the
table. That is SQL's rule, and it is the one this layout makes easiest to lose,
because the null sentinel is an ordinary negative integer to the packed column.

**`!=` is complement, which is *not* SQL's rule.** `language != c` admits a row
with no language, where SQL would return UNKNOWN and drop it. Retrieval wants the
complement far more often than it wants three-valued logic, and the surprising
half of SQL's answer is one term away: `language!=c` with `language=?` is exactly
`<>`.

### 5.6 Prefix

`^=` means **`str.startswith`**, over the distinct paths the catalog holds. It
does not mean "is under this directory", and the difference is not academic: in a
corpus holding `training/llvm/data/a.md` and `training/llvm/database.md`, the
prefix `training/llvm/data` starts both.

The catalog does keep per-directory postings, and a prefix ending in `/` is
answered from them — but only then, because that is the one shape where the two
readings provably agree: every path starting with `dir/` is a path under `dir`,
and conversely. Any other prefix walks the distinct paths. That walk costs
0.0218 ms over this corpus's 310 distinct paths, which is why the shortcut that
used to answer every prefix was removed rather than repaired: it was not buying
anything worth a wrong answer.

The same rule applies to a prefix that happens to name a whole file. `^=a/b.md`
admits `a/b.md.bak`, because `a/b.md.bak` starts with `a/b.md`. A caller who
means one file spells it `source_path=a/b.md`.

**Exactly one separator comes off.** The shortcut removes the single trailing
separator its guard proved is there, and no more. Stripping every one of them
mapped `training/llvm//` — ordinary output of joining a directory that already
ends in a separator — onto the counted directory `training/llvm`, and answered
its whole contents for a string that starts no path at all.

### 5.7 The reserved character

The catalog marks a row that carries no value with a key built from a **NUL
byte**, and it separates the two halves of a joint-statistics pair key with the
same byte. Both are implementation spellings, and neither is a value anybody may
ask for: a NUL anywhere in a predicate value is **refused**, bare, quoted, inside
a set, embedded mid-value, or on `^=`.

Without that refusal the null key is a second spelling of `IS NULL` —
`language=<null key>` returned exactly the `language!=?` rows and its negation
exactly the `language=?` rows — which is the shape a canonical grammar exists to
remove (`docs/security/laws.md` L20: a reserved implementation value is not a
valid domain value). The refusal names the operator that answers the question
properly, and it costs nothing reachable: no record in this corpus contains a NUL
byte in any indexed field.

The refusal is a property of a **term**, not of the text grammar. It is made when
a predicate is constructed, so it holds for a term built from a column and a value
as much as for one parsed from `column=value` — the first spelling lived in the
value splitter, held for the parser alone, and left every caller that assembles a
term directly outside it (L14: a shared predicate must be total). A caller may
therefore enumerate the statistics of an indexed column and get keys back, one of
which is the null key; the term for that bucket is `column!=?`, and nothing else
spells it.

---

## 6. Statistics and estimates

Every selection carries an **estimate** and a flag saying whether that estimate is
a count or a bound. The flag is the load-bearing part: a bound reported as a count
is a wrong number that no correctness gate can see, because the rows are right.

- **A single indexed equality** is exact — the posting list length *is* the answer.
- **A conjunction** is estimated from stored pairwise joint statistics where the
  pair was counted at build time, and is otherwise a bound. It is exact only when
  one term determines it, or when the estimate is zero (nothing can be admitted by
  a superset of an empty set).
- **Joint statistics** are stored for **every** pair of indexed columns — the
  full joint distribution, not a sketch, which a corpus this size can afford
  because an indexed column is low cardinality by role. The pair key is the two
  column names **sorted** and NUL-separated, so the writer and the reader cannot
  disagree about which way round the table is stored.
- `MAX_JOINT_CELLS = 4096` bounds the **lookup**, not the storage: an estimate
  that would need more than that many pair lookups declines and lets the bound
  stand. The cap sits where the work is committed rather than being asserted
  about the data (`docs/security/laws.md` L3), so a column that grew to a million
  distinct values cannot put a million-entry cross product inside the estimator
  that exists to be cheaper than the answer.
- **A comparison is exact**, counted from the sorted index (§8) rather than
  bounded from the zone map. Pricing from the zone map was tried first, on the
  principle that estimating must not cost an artifact read, and measurement
  retired it: over this corpus the zone map calls a 25%-selective predicate 98%
  selective at every block size from 32 rows to a whole file, because an open
  interval keeps any block holding one large value. An estimate 16× over the
  truth is worse than the read it saves, and the predicate being priced is about
  to read that index anyway. Zone maps still prune **resolution** — §8 — which is
  the job they are sound for.
- **Two comparisons on one column are one interval**, and the interval is counted
  exactly. This is what makes `BETWEEN` unnecessary as an operator (§5.1) true of
  the *price* as well as of the rows: `char_count>=500 AND char_count<=500` is
  priced at the 3 rows it admits, not at the 831 of its tighter marginal.
  Comparisons on two different columns stay a bound, because the catalog holds no
  statistic relating two measurements.

---

## 7. The query planner

Retrieval is a **planned** query. The planner enumerates candidates, refuses the
illegal ones by structural rule, prices the rest on twelve axes, and minimizes one
named axis. This is the same shape BCIR already uses to choose an ASN.1 encoding
rule, over the same cost vector.

### 7.1 Legality, decided first and never from a measurement

The first four rules apply to every search. A `LookupRequest` supplies six
additional structural checks. Every refusal precedes pricing. A refused
candidate remains visible in the explanation and cannot win.

| Rule | Refuses |
|---|---|
| `exactness` | a lossy backend for a request that asked for the exact ranking |
| `availability` | a backend this host cannot reach |
| `coverage` | a plan that cannot see every row the predicate admitted |
| `materialization` | a plan that cannot produce the text the caller asked for |
| `binding` | a set with a different corpus fingerprint, row count or ordered row IDs |
| `space` | a vector from a different model, revision or dimension |
| `generation` | a missing or mixed full digest across the snapshot, request, engine, sets or supplied projection |
| `bounds` | malformed Q15 codes, dimensions, shard size, physical top-k or Q8 capacity |
| `fanout` | a cascade wider than 1,024 or a native sum over more than 1,024 eligible rows |
| `engine` | an absent stored engine column, a protected unmasked scan or a lossy fusion |

For a [protected lookup](#source-registry), the service supplies the registry,
identity, purpose and clock. Resolve the predicate against the current grants
before planning. Reject a stale or altered admission outright. An empty mask
returns zero rows. Revalidate before each score and before releasing IDs,
distances or text. A retrieval grant alone cannot authorize training.
[SLM-2](tools/unicode/LOOKUP.md) defines the request and price examples.

SLM-3 pins `CASCADE_FANOUT_B` at **8** for the Track 1 recipe.
`LookupRequest.cascade` selects the first min(8k, eligible) rows by
(A distance, global row), then the first k survivors by (B distance,
global row). The low-level constructor still accepts an explicit breadth
and defaults to 1. The kernel ceiling bounds the requested product even
if fewer rows qualify. Sum requires all eligible distances from both
spaces and joins by global row. Native and differential sum stop at
1,024 eligible rows. The exhaustive reference can sum larger sets.
See [execution and tests](tools/unicode/LOOKUP.md#exact-shard-fusion).

[SLM-4](tools/unicode/LOOKUP.md#replay) records canonical DER on the
`BCIR-Unicode` arc. The input address is SHA-256 over the DER of
`LookupInputs` alone. The version 1 envelope holds four candidate verdicts
with twelve charges apiece, the chosen backend, at most 8,192 realized
scans and at most 1,024 ranked rows. Reject envelopes larger than 1 MiB.
A typed BER input must normalize to the same abstract value. Replay
compares all decisions against trusted inputs and rechecks admission
before delivery. A digest never grants access.

[SLM-5](tools/unicode/LOOKUP.md#projection) adds an optional SHA-256 pin to
the immutable space. When present it requires a query bound to that
projection and the space's generation. Validate the frozen policy digest,
provider, ordered output rows, input width and group boundaries before
native scoring. Normalize the BCIRQ8 row products and quantize with the
same Q15 encoder as the reference. Refuse undefined directions. The Q8
projection precedes ranking. Exactness applies to its resulting Q15 vector.

No amount of speed makes the Q8 view legal for a request that asked for the exact
ranking. That is `accuracy`, and it is a legality question first and a priced axis
second.

### 7.2 Objectives

Each objective names the cost axis it minimizes:

| Objective | Axis | Means |
|---|---|---|
| `EXACTNESS` | `accuracy` | the exact Q15 ranking, whatever it costs |
| `LATENCY` | `compute` | least work |
| `FOOTPRINT` | `memory` | least resident |
| `STARTUP` | `compile` | least time before the first answer |

`EXACTNESS` is not "no objective": it is the named objective whose answer is the
definition — the degenerate case this rail pins.

Ties break by the scalarized cost and then by declaration order, so the same
request against the same catalog picks the same plan on every host. A planner
whose choice wobbles cannot be gated.

### 7.3 The cost model

Constants are calibrated wall-clock measurements on one host. They exist to
**order** plans; nothing gates on them, and no optimality is claimed from them
(TMSAO-4: heuristic, no claim). A host where they are wrong picks a slower plan,
never a wrong answer — which is why legality is decided without them.

Two constants are asked rather than assumed, because each names an artifact the
caller may already have:

- `kernel_cached` — is the compiled kernel on disk, or must it be built?
- `derived_cached` — does the embedding set **store** its row-squares column, or
  must the reader rebuild it? (§8.4)

A constant that is wrong by a factor which **reorders** the plans is not an
approximation, it is a defect: the planner is then choosing confidently in the
wrong direction. `training/plans/baseline-v1.json` pins the resulting decision for
a fixed query set across three availability configurations and both derived-column
states, so a constant that starts reordering plans is a finding (§16, S18).

---

## 8. Retrieval

### 8.1 Embedding sets

An embedding set is a directory declaring `bcir-training/embedding-set/v1`:

```
manifest.json   model, revision, dim, coverage, parts, digests
index.jsonl     one row per vector, in catalog row order
vectors.f32     the unit vectors as stored
vectors.q15     the BCIR-native Q15 codes
squares.u32     ‖p‖² per row — a materialized derived column (optional)
```

A provider declares its own `semantics`, so no consumer has to find that out by
experiment: `lexical-hash-v1` declares `semantics = "lexical"`, a sentence
transformer declares `"learned"`. Both declare `normalize = "l2"`.

The lexical provider records revision `2` for [Unicode 17 normalization](UNICODE_LANGREF.md#11-packaged-training-tables).
Rebuild older sets before querying; the manifest schema stays at v1.

### 8.2 The Q15 code space

Codes are BCIR's symmetric Q15: signed `int16`, `Q15_SCALE` = `32767`, with `-32768`
forbidden so the space stays symmetric about zero and negation is lossless — the
same discipline `runtime/c` applies to Q8's `-128` and Q4's `-8`. Quantization
rounds half away from zero, matching BCIR's own rule rather than Python's
banker's rounding.

Quantization is valid only for L2-normalized vectors. For two unit vectors,
`‖a-b‖² = 2 - 2·cos(a,b)` is strictly decreasing, so an exact squared-L2 ranking
**is** a cosine ranking — which is what lets retrieval run on `bcir_ai_q15_topk`
and be compared for bit equality rather than within a tolerance.

### 8.3 Backends

| Backend | Arithmetic | Exact? | Needs a kernel |
|---|---|---|---|
| `reference` | Q15 integers in pure Python | yes — **the definition** | no |
| `native` | the same ranking through `bcir_ai_q15_topk` | yes, bit-identical | yes |
| `q8` | BCIRQ8 cosine through `bcir_ai_q8_rows_dot_f64` | **no** — lossier by construction | yes |
| `both` | `reference` and `native`, required to agree exactly | yes | yes |

`q8` is a different arithmetic, not a third spelling of the same one. No gate
asserts its ranking equals the exact one; what is worth knowing is how often it
agrees, and that is measured and reported rather than assumed.

`q8` also takes no eligibility mask — it is a rows-dot, not a top-k — so a
selection filters *after* its scan. The planner prices that honestly, which is one
reason a narrow predicate makes the native backend win.

### 8.4 Derived columns

`‖p‖²` per row is needed because `topk_reference` scores with the expanded form
`‖q‖² + ‖p‖² - 2(q·p)`, leaving one dot product as the only per-row work. The term
is neither optional nor constant: the codes come from unit vectors so every square
is *near* `scale²`, but quantization moves each one, and rows closer together than
that spread would reorder if it were dropped.

So it is **stored**, not dropped — `squares.u32`, `uint32` little-endian, in row
order. A stored derived column is a new way to be wrong in the worst shape: right
length, right dtype, every value wrong, exit 0. Three properties are therefore
checked before it is trusted, and any failure falls back to computing:

1. `derived_from` — the digest of the codes these squares were computed over —
   names the codes this manifest describes;
2. the column's own `sha256` matches its bytes;
3. its row count is the set's.

A set built before the column existed has no such file, loads, and returns the
identical ranking. That is the non-disturbance rule, not a special case.

---

## 9. The relational surface

### 9.1 ORDER BY

Ordering is total and stable. A numeric column orders by its packed values with
**absent last in both directions** — absent is not small, and it is not large
either; sorting it as though it were is how a "shortest chunks" query comes back
full of rows that were never measured.

Equal values keep row order in **both** directions. A single key with
`reverse=True` would reverse the tiebreak along with the key, and a page boundary
falling inside a run of equal values would then repeat or skip rows.

Two strategies produce identical rows, so the choice is about time only:

| Strategy | How | Chosen when |
|---|---|---|
| `index` | read `order.bin`, keep the admitted rows | no predicate, **or** admitted share ≥ `ORDERED_INDEX_SHARE` |
| `sort` | sort the admitted rows directly | admitted share < `ORDERED_INDEX_SHARE` |

`ORDERED_INDEX_SHARE = 0.70`. The choice is returned as a *value* rather than made
inside a branch, so a gate can assert which path ran — otherwise the decision
would be the one thing about the slice that nothing could observe.

### 9.2 Range resolution

The sibling decision, with its own measured constant: `SORTED_SCAN_SHARE = 0.70`
chooses between seeking the sorted index and scanning the packed column. Below it
the seek wins by up to 90×; over the whole table the scan wins by about 6×,
because a scan produces rows in order for free while a seek has to sort what it
found.

### 9.3 Aggregates and grouping

`COUNT`, `MIN`, `MAX`, `SUM` and `AVG` over a measurement column, `GROUP BY` over
an indexed column, and `HAVING` over the group summary. An **unfiltered** group
count is answered from statistics the build already wrote and reads no row at all;
a filtered one intersects postings. Which of the two ran is reported, because "it
was fast" and "it read nothing" are different claims.

### 9.4 Equi-joins

Each `joins.Side` selects an indexed scalar column and optional predicates
from an authenticated catalog. The two sides must share a generation and
a declared key type. Missing values never match. After selection,
`joins.cardinality` sums the products of the two counts for each shared
key. Duplicate values on either side therefore contribute every matching
row pair.

`joins.execute` returns pairs in left then right row order. It refuses
an oversized result before emission. The caller may lower the maximum
of 1,048,576 pairs. For [ranked grounding](tools/unicode/LOOKUP.md#catalog-joins),
the reader instead intersects each request's ranked rows with the matching
subject and relation postings. Only those ranked edges count against
the bound, and surviving rows keep their original rank order.

---

## 10. Generations and publication

### 10.1 Content addressing

A chunk generation keeps the first 16 hex digits of its corpus fingerprint
after `g-`. Labels, parent links and extra metadata do not affect that ID.
[Unicode character generations](UNICODE_LANGREF.md#6-profile-bound-generations)
use a separate root and schema. Their digest also covers the admitted
profile, archived pins, repertoire, ordering, receipt and catalog artifacts.
An unchanged build reuses its original directory and parent on either rail.
The only mutable name is `CURRENT`; a reader resolves it once, or requests
a specific generation by ID.

### 10.2 Atomic publication (ACID across artifacts)

Six artifacts must become visible together or not at all. There is no log to
replay, so the ordering *is* the durability argument:

1. every artifact is written to a temporary file in the destination directory,
   `flush`ed, and **`fsync`ed** — a rename that reaches the directory before the
   file's bytes reach the disk publishes a name for content a crash can lose;
2. each is `os.replace`d into the publication directory, which is atomic;
3. the directory itself is synced, where the host has a way to say that (POSIX
   needs it; Windows has no directory handle and an already-ordered rename, so the
   call is a declared per-host no-op rather than an omission);
4. **only then** is `CURRENT` swapped to point at the completed set.

A reader therefore never observes a partial publication, and a crash at any step
leaves `CURRENT` naming the previous complete set. Superseded publications are
pruned, never the current one.

---

## 11. Incremental builds

A rebuild re-embeds only what changed, and the **containment rule** is what makes
that safe: a derived set may reuse a row only if the part that row belongs to is
byte-identical to the part the reuse was recorded against. Reuse is reported —
how many rows were reused, how many recomputed, and which parts changed — because
a reuse rate nobody prints is a correctness claim nobody checks.

---

## 12. Subsystem interfaces

Seven modules under `training/tools/db/`, one per kind of question. They exist so
that a caller depends on the question it is asking rather than on the whole
engine, and so that two callers asking the same question cannot answer it two
ways.

| Module | Answers | Deliberately does not |
|---|---|---|
| `engine` | how to load a module and open a catalog | decide anything about the data |
| `relational` | rows, in an order, without vectors | rank |
| `joins` | how many and which row pairs have equal keys | rank or authorize rows |
| `retrieval` | which rows a search may consider, and what they say | score, or know what a kernel is |
| `analytics` | how many, grouped by what, aggregated how | return rows |
| `ingest` | row order, parts, and what changed | query |
| `sources` | source identity, revision, eligibility, historical replay and scoped rows | fetch a URL, train or rank |

The split between `relational` and `retrieval` is the load-bearing one: both
return rows in an order and they mean different things by "order". A tool that
quietly reordered a ranked result would be answering a different question than it
was asked, so the two do not share an entry point.

`engine` exists because every tool here runs as a script from the repository
root: a plain `import catalog` resolves differently depending on how the tool was
invoked, and each tool used to answer that for itself, differently.

---

### Source registry

The [offline reader](tools/unicode/offline_rag.py) indexes only validated,
digest-matched UTF-8 captures. Each record has exactly three nonempty
tab-separated fields for subject, relation and value. The reader compares
the first two after packaged NFC, full case folding and NFC. Citations
carry logical source and object, current revision, SHA-256 and half-open
byte offsets into the original capture. The hosted trusted reader replays
the lookup before release, checks the current source scope and withholds
unsupported or conflicting answers. See [the trial](tools/slm/SLM67_RESULTS.md)
for the measured limits.

`db.sources.Registry(root)` is an offline, trusted-publisher interface.
`root/sources.v1` is separate from corpus generations. Keep it on an
access-controlled filesystem. The administrator supplies the principal,
organization, event order, clock, source validation and mapping from a
capture to derived rows. Use opaque locators without secrets. The registry
never follows a locator. Its grants do not protect direct access to the
filesystem or to the repository's unscoped research tools.

`apply(events, base=..., payloads=..., catalog=...)` accepts a nonempty JSON
array of operations against an exact current digest (`None` for creation).
Each operation has `op`, `org` and `at`. Times are nondecreasing nonnegative
integer seconds through 2^63−1, including ties in supplied order. Live
requests cannot precede the latest event. Supply a trusted current time
on every use. Text fields are nonblank, at most 2,048 Unicode scalars,
without C0 controls. Unknown fields, duplicate JSON keys and booleans in
integer fields are errors.

| Operation | Additional fields | Effect |
|---|---|---|
| `policy` | `purposes` | Replace this organization's allowed purposes. |
| `register` | `source`, `kind`, `locator`, `refresh_after`, `retain_for` | Discover a unique source in the organization. Kind is `file`, `download`, `link`, `enterprise`, `model` or `system`. Intervals in seconds satisfy 0 < refresh ≤ retention. |
| `save` | `source` | Mark the source as saved before the first capture. |
| `grant` | `source`, `user`, `purposes` | Replace the user's grant for this source. |
| `capture` | `source`, `object`, `payload`, `provenance`, `license` | Resolve a label to caller-supplied bytes. Store the size and SHA-256 in place of the label. |
| `validate` | `source`, `object`, `revision` | Attest validation of the current fresh revision. |
| `index` | `source`, `object`, `revision`, `keys` | Replace a validated revision's binding using unique nonempty keys from a supplied catalog. Record the manifest digest and each keyed record digest. One catalog key belongs to one revision per manifest. |
| `approve` / `withdraw` | `source`, `object`, `revision` | Approve a validated fresh revision for learning or withdraw the approval. |
| `revoke` | `source` | Permanently close the source and all its objects to live use. |

Source and object IDs hash the organization and logical source key, then
the source ID and logical object key. A revision hashes the object ID,
predecessor (initially null), capture time, exact-byte SHA-256, length,
provenance and license. Each ID hashes the canonical JSON array starting
with `bcir-training/sources/v1` and `source`, `object` or `revision` followed
by those fields. Identical content with unchanged provenance and license
before retention expires refreshes the last check only. Otherwise a new
revision supersedes the old one without validation, index or approval.
At the refresh deadline a revision is stale. At the retention deadline
measured from capture it expires even if refreshed. These are use limits.
Historical metadata persists and external payload deletion is separate.

Purposes are distinct subsets of `retrieve` and `train`. Both organization
policy and a user grant must allow the purpose. Missing or empty means
deny. `decide(org=..., source=..., object=..., user=..., purpose=..., at=...)`
requires an active, fresh, validated revision plus indexing for retrieval
or explicit approval for training. It returns a decision with the request,
generation, identity pins and reason. `replay(receipt)` checks the recorded
decision against that generation only. Receipts are reproducible statements,
not signed attestations or reusable credentials. `check_bytes` rechecks a
training request against CURRENT, its revision and the exact supplied bytes.

For indexed data, `admit(catalog, terms, org=..., user=..., purpose=..., at=...)`
intersects the current eligible keys with the database predicate. An empty
row tuple admits nothing. `fetch(catalog, admission, rows, at=...)` checks
the live mask and pins again, verifies the returned records and refuses a
changed registry. Keep the admission with the trusted caller. Apply the
mask before ranking. Existing unscoped scorers remain repository-only.

`events.json` stores `schema` and the full measured `events` array as sorted,
compact, ASCII-escaped JSON plus LF. The full lowercase SHA-256 of those
bytes names the generation. Other JSON digests omit the LF. Inputs and
snapshots are bounded to 16 MiB of JSON each. Replay is linear in history.
One writer uses a directory lock, immutable staging and the existing
generation publisher's durable swap of `CURRENT`. Concurrent or stale
writers fail. After an interrupted writer, check that it has stopped,
verify the previous head and inspect the staging directory before removing
a stranded `.writer` lock. Never replace a damaged head with an empty log.

#### Offline example

Save this array as `batch.json`. The supplied file is a local capture.
No source file path or payload bytes enter the log.

```json
[
  {"op":"register","at":1,"org":"lab","source":"manual","kind":"link","locator":"https://example.invalid/manual","refresh_after":60,"retain_for":600},
  {"op":"save","at":2,"org":"lab","source":"manual"},
  {"op":"capture","at":3,"org":"lab","source":"manual","object":"intro","payload":"copy","provenance":"edition-1","license":"fixture"},
  {"op":"policy","at":4,"org":"lab","purposes":["retrieve"]},
  {"op":"grant","at":5,"org":"lab","source":"manual","user":"reader","purposes":["retrieve"]}
]
```

```bash
printf 'offline example\n' > copy.txt
python3 training/tools/source_registry.py --root build/demo apply batch.json --base new --payload copy=copy.txt
python3 training/tools/source_registry.py --root build/demo describe --org lab --source manual --object intro
python3 training/tools/source_registry.py --root build/demo verify
python3 training/tools/source_registry.py --root build/demo decide --org lab --source manual --object intro --user reader --purpose retrieve --at 6 > receipt.json
# Expected exit 3 with reason unvalidated
python3 training/tools/source_registry.py --root build/demo replay receipt.json
```

Use `describe`'s revision for validation and indexing, the `verify` digest
as `--base` for the next batch, and `--catalog` with `--chunks` for indexing.
A malformed batch exits 1. The [database tracker](../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#database-delivery-tracker)
and the focused gate `python3 training/tools/verify_database.py --sources-only`
give the next build. The full gate adds a real catalog and predicate check.

---

## 13. The machine-learning rails

| Rail | Module | Produces |
|---|---|---|
| chunking | `build_chunks.py` | Tier-2 chunk records |
| embedding | `embed_chunks.py` | embedding sets (§8.1) |
| retrieval eval | `build_eval_queries.py`, `evaluate_retrieval.py` | a judged query set and measured recall |
| concept memory | `build_index_memory.py` | an index-backed memory whose retrieval is *readable* |
| distillation | `distillation.py`, `build_distillation.py` | Tier-3 records (§2) |
| grading | `grading.py` | subject-independent autograding |
| dataset export | `dataset_export.py`, `export_training_examples.py` | deterministic JSONL into BCIR's own training stack |
| substrate survey | `ml_components.py` | what BCIR already provides for ML, as data |

Four rules hold across all of them:

- **One `RawDocument` per source, not per chunk.** A document split into chunks is
  still one document; counting it as many inflates every corpus statistic.
- **Held-out records stay held out.** A record in the evaluation split must not
  reach the supervised export, and the gate checks the split rather than trusting
  the exporter.
- **The baseline is matched.** A retrieval metric compared against an unmatched
  control measures the mismatch.
- **Preferences are decided by a verifier, not by a rater.** Where the corpus
  emits a preference pair, the preferred side is the one a tool accepted.

The shared rail owns the machinery; a subject owns its content and declares itself
through `subject_profile.py`. A subject that wants different grading does not fork
the grader — it declares what makes it different.

---

## 14. Host independence

**An artifact's bytes do not depend on the host that wrote it**
(`docs/security/laws.md` L24). This is the one property the rail claims over every
system it has been compared against, and it is enforced in four places:

1. **Line endings.** Every text artifact writer pins `newline="\n"`. Python's text
   mode otherwise translates to the platform's ending, which moved the corpus
   fingerprint, every recorded `sha256`, every part digest, and `locator.bin`'s
   offsets on Windows — an identical corpus with a different content address.
2. **Byte order.** Every binary artifact is little-endian by contract, byte-swapped
   on a big-endian reader.
3. **No timestamps.** The manifest records size and digest, never `mtime`. A
   modification time makes `catalog.json` unreproducible across directories, and
   the cost of digesting the corpus on every load is paid deliberately (§15).
4. **Canonical JSON.** Sorted keys, fixed separators, trailing newline.

---

## 15. Measurement discipline

Every measured row carries a **class**, and the class decides what it may be used
for:

| Class | Meaning | May gate |
|---|---|---|
| `exact` | a deterministic count — modules imported, bytes read, rows scanned, parts pruned, which strategy ran | **yes** |
| `ratio` | one measurement over another in the same process | within a 25% band |
| `wall` | an absolute duration | **never** |

`training/tools/perf_suite.py` measures eight families — `startup`, `catalog`,
`resolve`, `aggregate`, `order`, `fetch`, `build`, `memory` — and `--compare`
holds `exact` rows to equality and the rest to the band. A recorded baseline is
host-local and is not tracked: comparing one machine's milliseconds against
another's reports a finding per row, and not one of them is about the code. The
decisions that must hold across hosts are pinned by `plan_baseline.py`, in exact
terms that do not involve a clock.

This host has no PMU, so there are no cycle or cache-miss rows and none are faked.

---

## 16. The gates

| Gate | Verifies |
|---|---|
| `verify_database.py` | the table, the grammar, the planner, the artifacts, the publication rules |
| `verify_embeddings.py` | attribution, alignment, non-degeneracy, digests, the Q15 rounding rule, the derived column, determinism across two builds |
| `verify_retrieval.py` | the judged query set and the measured retrieval properties |
| `verify_corpus_records.py` | Tier-3 record shape, splits and leakage |
| `verify_training_export.py` | the export is deterministic and the held-out split is respected |
| `verify_grading.py` | the grading kernel, against its own fixtures |
| `verify_ml_components.py` | the ML substrate survey against the hosted stages |
| `verify_langref.py` | **this document** against the code it describes |

`verify_database.py` runs these named check groups, in this order — the list
is complete, and `verify_langref.py` reconciles it against the names the gate
actually registers, in both directions, because a list mirrored by hand drifts
(`docs/security/laws.md` L15):

`interfaces-boundary`, `interfaces`, `host-byte-order`, `S1`, `S2`, `S3`, `S4`,
`aggregates`, `line endings`, `schema`, `constraints`, `S7-grammar`, `quoting`,
`reserved character`, `estimates`, `coverage`, `S4-prefix`, `S8-intervals`,
`pagination`, `require-native`, `set-catalog`, `S7-ranges`, `S7-presence`,
`S7-groups`, `ordering`, `planner`, `order strategy`, `explain`, `S5`,
`S5-incremental`, `S6`, `S6-staging`, `S13`, `S13-repair`, `durability`, `S18`, `SLM-2`,
`source-lifecycle`, `source-policy`, `source-storage`, `source-scope`,
`source-catalog`, `source-cli`, `source-tracker`.

### 16.1 What a gate here must do

- **Every exit is a verdict.** A missing tool, a timeout, an unreadable input and a
  malformed configuration all return the structured report. A traceback in place of
  a report is itself a defect.
- **Anti-vacuity is a state, not a comment.** A gate that can pass without
  examining anything is broken while green. Ask of every checker: *what input makes
  every loop in it iterate zero times?* — then feed it that input in a test.
- **Prove the gate can fail.** For each new check, inject the defect it guards and
  watch it fire (RED) before landing the fix/gate pair (GREEN). A test asserting
  only the honest path passes against every defect.
- **A witness must hit its own law.** A check that asserts "a predicate forces a
  sort" using a predicate that admits most of the table is testing the presence of
  a WHERE clause, not the law it was written for.

---

## 17. Conformance

An implementation of this rail conforms when:

1. it produces byte-identical artifacts from an identical corpus on any host (§14);
2. its `reference` and `native` backends agree **exactly**, not within a tolerance;
3. every legality refusal in §7.1 is structural and decided before any price;
4. every estimate is accompanied by whether it is a count or a bound (§6);
5. a publication is visible in whole or not at all (§10.2);
6. every gate in §16 passes with zero unexplained skips, and each check has been
   seen to fail against its own injected defect.

---

## 18. Provenance

The slice ladder, and the pull request each slice landed in. Slice IDs are the
vocabulary the code comments and the roadmap both use.

### 18.1 Before the ladder

| PR | What it did |
|---|---|
| — | `llvm-training/`: a 20-chapter LLVM IR curriculum, examples, exercises, autograder, opt-diff goldens (§1) |
| #768 | closed the curriculum's ROADMAP gaps with checked material |

### 18.2 The corpus becomes a corpus

| PR | What it did |
|---|---|
| #769 | restructured `llvm-training/` into `training/llvm/`, added the multi-subject layout and the three model-training tiers |
| #770 | measured retrieval, added the index-backed concept memory, opened the edges into BCIR's training stack |
| #771 | fixed ten review findings and gated each fix |
| #772 | extracted the grading and dataset-export kernels so subjects share them (0.7) |
| #773 | inverted the distillation rail to subject-owned record sources; surveyed BCIR's ML substrate (0.8) |
| #774 | trained a learned embedding model from the corpus and reported the verdict honestly against a matched control |

### 18.3 The corpus teaches the IR it belongs to

| PR | What it did |
|---|---|
| #775 | the corpus teaches BCIR itself (Phase 1.6) |
| #776 | Phase 1 slices 1.2 and 1.5; fixed a fail-open in the mapping gate |
| #777 | Phase 1 complete — the corpus at LLVM 23, the LangRef delta, comprehensive MLIR, an enforced SEMVER baseline |
| #778 | cross-referenced the corpus against the LLVM and MLIR surfaces and closed the gaps |

### 18.4 The retrieval rail becomes a database

| Slice | What it added | PR |
|---|---|---|
| S1 | content-addressed kernel cache | #779 |
| S2 | lazy derived columns | #779 |
| S3 | late materialization of chunk text | #779 |
| S4 | a predicate that reaches the kernel | #779 |
| S5 | incremental sets with a containment rule | #779 |
| S6 | generations, and reading an old one | #779 |
| S7 | zone maps, range and presence operators, grouped aggregates and HAVING | #779 |
| S8 | a sorted index per measurement column | #779 |
| S9 | parts stop being subject-shaped | #780 |
| S10 | a measured threshold for the seek/scan choice | #780 |
| S11 | the database layer becomes host independent | #780 |
| S12 | one interface module per subsystem | #780 |
| S13 | ACID publish across artifacts | #781 |
| S14 | type-safe table access from one declared schema | #781 |
| S15 | exact joint statistics for conjunctions | #781 |
| S16 | operator-coverage closure in the gate | #781 |
| S17 | domain and NOT NULL constraints | #781 |
| S18 | plan-regression detection | #781 |
| S19 | the row-squares column is stored, not rebuilt | #782 |

### 18.5 Defects found by the rail's own analyses

Landed with their fixes, each caught by a named check thereafter:

| Defect | Symptom | PR |
|---|---|---|
| comma/quoting | a value containing a comma silently became two values | #781 |
| conjunction estimates | a bound was reported as a count for most indexed pairs | #781 |
| catalog reproducibility | `catalog.json` differed across directories; the determinism gate built twice from one directory, so it was vacuous | #781 |
| type-as-null | a measurement of the wrong type was counted as unmeasured | #781 |
| line endings | the corpus had different bytes, and a different content address, on Windows | #781 |
| q8 setup mispricing | one cost constant 37.5× low chose a measurably slower plan on a partial build | #782 |
| ORDER BY threshold | a wide predicate was sorted row by row beside an unused index | #782 |
| EXPLAIN verdict | a plan forced by a flag was reported as the planner's choice | #782 |
| reserved character | the catalog's null key was reachable as a domain value, giving `IS NULL` a second spelling (§5.7) | #784 |
| prefix semantics | `^=` answered "under this directory" where it means "starts with", dropped rows, and called the count exact (§5.6) | #784 |
| prefix witness | the check for `^=` compared it against counts computed by the implementation's own rule, so it passed on every answer | #784 |
| sorted-index tautology | `split == counted` read the same statistic on both sides of its comparison | #784 |
| aggregate `scanned` | an all-null filtered aggregate reported `scanned: 0`, the free path's own signature | #784 |
| interval pricing | two comparisons on one column were priced at the tighter marginal, 277× loose on a one-value interval (§6) | #784 |
| LangRef drift | §3.1, §4.5, §5.2, §6 and §16 described a system that never existed; the matrix is now probed, not prose | #784 |
| a registered test module | thirteen tests were registered, counted, and never run, because `run_all` cannot see a test inside a class | #784 |
| repeated separator | the prefix shortcut stripped *every* trailing separator, so `^=training/llvm//` answered a directory that no path starts with, `[exact]` (§5.6) | #784 |
| ranked OFFSET | a ranked page was truncated rather than shifted, so page two of every ranked query was empty at exit 0 | #784 |
| `--require-native` | `--backend auto` names no backend, so the flag was read against a request rather than against what ran; `--objective startup` picks the pure-Python plan and exited 0 | #784 |
| set/catalog binding | nothing bound an embedding set to a catalog, so a ranked row number meant a different chunk in each and the two halves of a line came from different records (§4.4) | #784 |
| artifact digests | the set records four digests and one reader dereferenced one of them: the index was read on the manifest's word, the codes on a length check, `vectors.f32` on nothing | #784 |
| kernel rejection | a kernel that loaded and then refused its arguments raised the same class as a missing compiler, so `--top-k 2000` printed "native backend unavailable" and exited 0 | #784 |
| OFFSET witness | the only check naming OFFSET compared `full[o:o+k]` against `full[o:][:k]` — an identity of Python slicing, so it could not be handed False | #784 |
| generation durability | `generations.py` held no `fsync` at all, so a generation's chunk copies, manifest and `CURRENT` pointer were renamed into place over contents the kernel had not written down (§10.2) | #784 |
| phantom generation | a publish killed at its final rename left `.staging-<id>/` holding a complete manifest, and `listing` reported it under the real id — which `read` could not then open | #784 |
| wedged repair | a set left incomplete by an interrupted publish could never be republished: the rename that would repair it cannot land on a non-empty directory, so every later rebuild died with a raw `OSError` | #784 |
| durability on a read-only input | the first fsync pass reopened each staged file `r+b`, which Windows needs and which fails with `PermissionError` for a read-only source chunk whose mode `copy2` had faithfully carried over; writing and syncing through one descriptor depends on neither (§10.2) | #784 |
| the reserved character, at the term | the refusal lived in the value splitter, so it held for a parsed predicate and not for one built from a column and a value — and building one was how this file's own gate enumerated index keys (§5.7) | #784 |
| the binding, above the join | requiring the set/catalog binding above every ranking refused `--materialize full`, which reads chunk records by id and joins no row numbers, and told the caller to pass the flag they had just passed (§4.4) | #784 |

---

## 19. Reading order

- `training/CORPUS_STANDARD.md` — the three-tier contract, and what a new subject
  must deliver.
- `training/DATABASE_ROADMAP.md` — why each database mechanism exists, the
  comparative analyses against existing systems, and the measurements.
- `training/ROADMAP.md` — what is planned next.
- `training/UNICODE_ROADMAP.md` — the repository-owned Unicode 17.0 database:
  its source of truth, on-disk form, engines, staging and slices.
- `training/SLM_ROADMAP.md` — the small-language-model program built on that
  database: the hybrid SQL/vector lookup schema, the token-level record
  pipeline, and its slices.
- `docs/BCIR_LANGREF.md` — the IR this rail indexes, and the cost vector it prices
  with.
- `docs/security/laws.md` — the gate-authoring laws §15.1 summarizes.
