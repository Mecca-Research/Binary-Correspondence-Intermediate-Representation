# Constructing a small language model within BCIR — roadmap

> **2026-12-26 · SLM-1–13 roadmap.** Two UC-8b studies tested feature
> inputs. The [H2 recall results and next training step](tools/slm/H2_NEXT.md)
> keep four-layer GQA as the control. [SLM-2 through SLM-5](tools/unicode/LOOKUP.md)
> have hosted witnesses. [Offline transfer, SLM-6 and SLM-7](tools/slm/SLM67_RESULTS.md)
> are complete for structured captures and tabular alignment. [UC-9 Greek](tools/slm/UC9_RESULTS.md)
> replays the same questions and checks prose retrieval.
> [UC-9 Cyrillic](tools/slm/UC9_CYRILLIC.md) repeats both controls with new
> Cyrillic and mixed-script cases. [Armenian and Georgian](tools/slm/UC9_ARMENIAN_GEORGIAN.md)
> add separate profiles and literal lookalike tests. [Hebrew and Arabic](tools/slm/UC9_HEBREW_ARABIC.md)
> bring the comparison to seven frozen profiles. [Syriac](tools/slm/UC9_SYRIAC.md)
> adds an eighth and a separate direct SLM-7 feature study on three RTL scripts.
> [Thaana](tools/slm/UC9_THAANA.md) adds the ninth profile and nine matched
> SLM-7 fits. [NKo](tools/slm/UC9_NKO.md) adds the tenth profile and nine
> more fits. [Devanagari](tools/slm/UC9_DEVANAGARI.md) adds the eleventh profile,
> nine direct fits and a conjunct panel. [Bengali](tools/slm/UC9_BENGALI.md)
> adds the twelfth profile and nine fits. [Gurmukhi](tools/slm/UC9_GURMUKHI.md)
> adds the thirteenth profile and nine fits. [Gujarati](tools/slm/UC9_GUJARATI.md)
> adds the fourteenth profile and nine fits. [Odia](tools/slm/UC9_ODIA.md)
> adds the fifteenth profile and nine fits. [Tamil](tools/slm/UC9_TAMIL.md)
> adds the sixteenth profile and nine fits. Tamil alone combines three Mn
> and eleven Mc marks before the digest sort, using eight for training
> and two for evaluation. [Telugu](tools/slm/UC9_TELUGU.md) uses the
> original Mn sample for nine fits and adds the seventeenth profile.
> [Kannada](tools/slm/UC9_KANNADA.md) pools eight Mn and fifteen Mc
> marks in digest order. The nine fits use eight training marks and
> two held-out marks. [Malayalam](tools/slm/UC9_MALAYALAM.md) uses
> the original Mn sample and binds nine checkpoints and their stages
> to AIS-1 epochs. [Sinhala](tools/slm/UC9_SINHALA.md) pools six Mn and
> fifteen Mc marks, checks nine fits and reruns the reader on the
> planned Q15 results. [Thai](tools/slm/UC9_THAI.md) checks nine fits
> and compares solo, batch and cache decisions on 42 serving epochs.
> [Lao and AIS-4](tools/slm/UC9_LAO.md) check aligned features, ordered
> subject and relation masks and release evidence. [Tibetan and AIS-5](tools/slm/UC9_TIBETAN.md)
> check streaming text against all 23 record profiles and the original
> SLM-1 corpus. [Hangul storage](UNICODE_LANGREF.md#1422-uc-9-hangul-storage)
> preserves these profiles. [Hangul](tools/slm/UC9_HANGUL.md) holds out
> entire leading Jamo groups and checks all 24 profiles. Keep these
> results as controls for system optimization trials before Han.
> Preserve the [paired results](tools/slm/SLM45_RESULTS.md).
> [Joint build order](../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md) ·
> [Archived comparisons and next experiment](#7-evaluation). The stable ABI
> and the boundary between learned proposals and verification still apply.
>
> **It depends on [`UNICODE_ROADMAP.md`](UNICODE_ROADMAP.md).** Every slice here
> that reads a character property names the Unicode slice it needs; the Unicode
> roadmap depends on nothing here. Within the ML program it extends **Phase F1**
> of `docs/machine-learning/BCIR_ML_AI_INTEGRATION_ROADMAP.md` — sequence-interface
> promotion, whose pin list already names "the Unicode database" and whose §8.5
> records "Built-in tables (Unicode DB → the F1 tokenizer …) ABI machinery
> exists; F1 unstarted" — and it sits in capability track CT3 (frontends) as that
> document's §4 places F1. No new capability-track number is created.
>
> **Scope in the foundation phase (2026-11-08, `docs/BCIR_MASTER_ROADMAP.md`
> §3.1): SLM-1 to SLM-7 run before the drivers resume, after UC-1 to UC-8.**
> - SLM-2 to SLM-5 complete the hybrid database: a planned, priced, refusable and
>   replayable lookup.
> - SLM-1, SLM-6 and SLM-7 are the laboratory's initial lessons.
> - SLM-3 runs on synthetic sets until UC-10 supplies the two real spaces.
> - SLM-7b stays optional.
> - SLM-8 to SLM-13 are deferred and interleave with the drivers afterwards.
>
> **First comparison:** H1 for general text and state size, B1 for technical
> text and decode, B0 for recall. The native dense decoder is the parity
> reference. Reproduce each candidate on the target hardware before choosing.
>
> **How the lab joins the database and Unicode as one system** is
> `docs/BCIR_AI_SYSTEM_ROADMAP.md` (design). SLM-2's `generation` rule generalizes
> to a knowledge epoch every certificate names (AIS-1). SLM-6's verify callbacks
> become the agent-coding loop's verify service (AIS-8). The L0–L3 ladder of §2.11
> becomes the placement of the infer and store roles.

## 0. The proposal, restated with its claims labeled

The proposal's thesis is that a small model (the proposal says 500M–3B
parameters) can carry less of language's *structure* in its weights if that
structure is supplied deterministically: the Unicode Character Database as a
runtime substrate (code points, categories, scripts, operators, radical-stroke
decomposition), the collation, confusability and IDNA algorithms as exact
engines, a relational lexical graph (roots, derivations, calques, lexical
fields) as tables the model queries, and a training curriculum that first
teaches the substrate, then morphology over trees, then graph traversal, then
register and rhetoric. The mechanisms it names — tabular pre-alignment records,
tree-constrained attention masks, recursive composition
`h_node = tanh(W [h_left || h_right] + b)`, a hybrid SQL/vector retrieval loss —
are each concrete enough to build and gate.

This repository's rule is that a claim carries its label. So, before anything is
built:

| Claim in the proposal | Label here |
|---|---|
| A 500M–3B model "can attain deep reasoning fluency … on a fraction of typical computational budgets" | **hypothesis**; the evaluation slices (§7) are how it would be measured; short 600M research runs (§7.1) are not quality evidence for this proposal (`docs/BCIR_MASTER_ROADMAP.md` §2.3: the 32M, byte-native and progressive models are untrained at useful scale) |
| "159,801 characters" in Unicode 17.0 | an expectation the Unicode roadmap's pin gate asserts; not restated as a fact here |
| The hybrid SQL/vector engine "replaces statistical guesswork" | the *lookup* is exact and deterministic (§2 gives the rules); what the model does with it is learned and stays labeled learned |
| Deterministic morphological base forms via UCA | **exact**: level-1 collation keys are computed, not learned (UNICODE_ROADMAP §6.2) |
| MMLU / ARC / GSM8K / MATH / CoLA results | **external benchmarks**; run only when their data is admitted as a cache/build product with provenance, never committed; no published number is restated as BCIR-measured (`docs/machine-learning/THIRD_PARTY_MODELS.md`) |
| Any throughput or cost number in this document | **modeled** unless a row says *measured* with a host and provenance; the planner's constants are labeled modeled and never gate (`training/tools/plan.py:23-27`) |

Everything BCIR emits is TMSAO-4 (heuristic, no optimality claim) until the
GEM+ lower-bound stack lands; that applies to every plan the lookup chooses.

## 1. What exists today, by name

The proposal describes the model as if it began from nothing. It does not. The
inventory below was read out of the tree for this document (file and line for
every item); §3–§5 wire into it, and the slice ladder in §6 names what is missing.

### 1.1 Four text-entry rails and their normalization contracts

- `bcir/hosted/training/bpe.py` — `BytePairTokenizer`: four specials
  (`<pad>=0, <bos>=1, <eos>=2, <unk>=3`) plus 256 byte tokens (id = byte + 4),
  canonical merges and [UC-7 normalization](UNICODE_LANGREF.md#11-packaged-training-tables).
  New `bcir.byte_bpe.v2` files bind NFC+LF to a Unicode generation. Legacy
  v1 is inspectable and decodable but unversioned. The token source and model export
  both bind that JSON, using the distinct byte conventions in §3.1.
- `bcir/kbcir/byte_latent.py` — `ByteVocabularySpec` (260 ids: octets 0..255,
  `bos=256, eos=257, pad=258, mask=259`, frozen), `encode_raw_sequence` (strict
  UTF-8, **no normalization**, per-scalar `UnicodeByteReference` spans),
  `decode_raw_bytes` (strict or replace); the hosted `byte_latent.py` models
  patch on byte indices with no code-point or grapheme awareness.
- `bcir/frontends/models/tokenizer.py` and `spm.py` — stdlib readers for HF
  `tokenizer.json` (byte-level BPE, no normalization, lossless by construction)
  and SentencePiece `tokenizer.model` (score-merge loop; only the `▁` space rule,
  no NFKC), each digest-tied to `ModelManifest.tokenizer_digest`.
- `bcir/kbcir/sequence_interfaces.py` — the dependency-free contracts of the F1
  portfolio: `canonical_substring_candidate`, `UnigramPiece`/`segment_unigram`
  (exact byte Viterbi), `ContinuedBPEExpansionPlan`, `FrozenTokenCodeSpec`,
  `CrossTokenizerProjection`.

Three incompatible special-id layouts coexist (bpe: pad 0 / bos 1 / eos 2 / unk 3,
bytes from 4; byte-latent: bytes 0..255, bos 256 / eos 257 / pad 258 / mask 259;
the hosted gate: bytes 0..255, unk 256 / `<s>` 257 / `</s>` 258 / `<pad>` 259) and
the C twin (`runtime/c/bcir_q8_model.[ch]`) contains **no tokenizer** — it
consumes ids and carries a 32-byte `tokenizer_sha256` it does not verify.
The separate native HF byte-BPE reader (`runtime/c/bcir_bpe.c`) does not
implement SLM-1's normalization, span map or record binding.

### 1.2 One production-shaped model, and a laboratory beside it

- `bcir/hosted/models/model.py` — `HostedLlama`: pre-norm RMSNorm decoder over
  the frozen `DecoderSpec` (`bcir/frontends/models/decode.py:46`), half-split
  RoPE, GQA, `F.scaled_dot_product_attention(..., is_causal=True)` **hard-coded
  with no mask argument** (`model.py:74`), SwiGLU without biases, optional tied
  embeddings, `hidden_states()` as the sanctioned boundary for auxiliary heads,
  `forward(input_ids, targets, loss_mask)` with a per-token loss mask. Its
  parameter formula is `decoder_param_count` (`decode.py:229`):
  `vocab·d + n_layers·(2d + 2d² + 2d·kv_dim + 3·d·d_ff) + d [+ vocab·d if untied]`.
- `train.py` — deterministic AdamW (warmup + cosine); the deterministic CPU
  rail is float32 only, and a cuda path with float16/bfloat16 exists and is
  not CI-gated (`train.py:40-52`); exact resume by batch index; `checkpoint.py` — content-addressed generations
  `step-XXXXXXXX-<model12>-<optimizer12>` committed by `latest.json`;
  `export.py` — HF-layout export that must re-ingest strictly through
  `hf_ingest` and refuses a tokenizer whose bytes do not match
  `corpus_manifest.tokenizer_sha256`.
- `bcir/hosted/training/` — `StageTrainSpec`, SFT / reward / DPO / PPO /
  reasoning-SFT stages, `relational_embedding_targets` + `relational_gram_loss`
  + `HostedEmbeddingStudent` + `train_embedding_distillation` (frozen
  cosine-matrix distillation with a torch-free floor), `TeacherProvider` /
  `RecordedTeacherProvider.from_jsonl` (frozen targets, never a gradient
  channel), the append-only `TrainingPipelineLedger` with a fixed stage DAG, and
  `bounded_reasoning_search(prompt_ids, budget, propose, verify)` — torch-free
  test-time search with pluggable `verify`.
- The three 2026-07-22 laboratories: `adaptive_transformer.py` (tied depth,
  variable width, an additive `[L, L]` mask materialized from the dependency-free
  `ReferenceWindowSpec.additive_mask` in `bcir/kbcir/adaptive_transformer.py`
  — the **only** attention-mask seam in the tree), `byte_latent.py`
  (`_SelfAttention.forward(values, *, causal, mask)`), and
  `sequence_interfaces.py` (`_GrowthBlock.forward(values, mask)`,
  `HostedProgressiveLanguageModel`). None may enter the stable Llama
  train-to-C path silently (`docs/machine-learning/BCIR_WHOLE_MODEL_REFERENCE.md`).
- The hosted gate trains 64 CPU steps of a tiny spec (`tools/models/run_hosted_model_gate.py`);
  `run_real_model_gate.py` pins TinyLlama → BCIRQ8 → standalone C parity. Both
  prove composition, not model quality, and say so.

There is a dependency-free transformer trainer, and the planned C training rail
is a separate thing:
- `runtime/c/bcir_train.c` is the planned rail: the M3 logistic step's kernels
  behind the StreamPack executor, which is still a logistic readout.
- `runtime/c/bcir_decoder_train.c`, over `bcir_tensor.c`, is the native decoder
  trainer. It trains the dense, causal Llama/SwiGLU decoder in C:
  - no allocation in plan, forward, backward, optimizer or a multi-step run;
  - bit-identical state at every thread count;
  - declared GEMM, exponential, reduction and bf16 contracts;
  - `bcir_decoder_forward`, `bcir_decoder_run` and a run from a launch program
    (`bcir_decoder_run_program`).

  It is measured against PyTorch slice by slice in
  `docs/research/BCIR_TRAINING_ACCELERATION_ROADMAP.md`, and the train rail
  (TRAIN-RAIL: `tools/models/train_rail.sh` over the `BCIR-Corpus-860K` recipe,
  `tools/models/configs/bcir-corpus-860k.json`) trains `docs/` and `training/`
  as data on CI.

The archived MIXER-EXT experiments and the open [#844](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/844)
port are separate evidence. Record the engine, ABI, guard policy and host;
do not assume this branch contains that implementation.

What is still absent: a KV-cache in `HostedLlama.greedy`, an attention mask on
the stable model (`F.scaled_dot_product_attention(..., is_causal=True)`), any mask
beyond causality in the native trainer's attention, and any tree, dependency-parse or
recursive-composition structure.

### 1.3 The native data plane: six kernels, eight entry points, one ABI

`runtime/c/bcir_ai_kernels.c` exports, under `BCIR_AI_ABI_VERSION 1`:
`bcir_ai_quantize_q8_f64`, `bcir_ai_quantize_q4_f64`, `bcir_ai_q8_matvec_f64`
(+ `_prevalidated`), `bcir_ai_q8_rows_dot_f64` (+ `_prevalidated`),
`bcir_ai_q8_values_validate`, and `bcir_ai_q15_topk` — exact-integer Q15 squared-L2
top-k over int16 rows with a per-row 0/1 eligibility mask. Every kernel borrows
its buffers, takes explicit capacities, forbids overlap, allocates nothing,
validates before writing, and returns 0 / −1 / −2; rounding is half-away-from-zero,
`x >= 0 ? floor(x + 0.5) : -floor(-x + 0.5)` (`bcir_ai_kernels.c:57`), mirroring
`bcir.kbcir.quantize._round_half_away`.
Memory class `hosted_tool`; header markers "borrowed", "must not overlap",
"allocate no memory" are enforced by `tools/c/check_memory_discipline.py`;
Python reaches them through `bcir/kbcir/native_ai.py` (single-TU build,
content-addressed build stamp) and the training corpus through exactly three
wrappers in `training/tools/bcir_native.py` (`quantize_q8`, `q8_rows_dot`,
`q15_topk`), which turn a host failure into `BackendUnavailable` (an honest skip)
and a kernel refusal into `KernelRejected` (never a skip). The kernels are never a
fallback.

Absent from the ABI, and therefore slices here: softmax, tanh, any activation,
LayerNorm (RMSNorm exists only as the freestanding twin `bcir_rmsnorm` in
`bcir_decode.h`, unbound from Python), matmul beyond matrix-vector, masked
attention (`bcir_gqa_attention_row` is causal-only, unbound), gather/scatter over
quantized storage, generic top-k over logits, and any string or code-point
primitive.

### 1.4 The database that already does hybrid lookup

`training/tools/` is a database (`DATABASE_ROADMAP.md` S1–S19): the chunk
table (`schema.COLUMNS`, `bcir-training/chunk/v1`), a content-addressed catalog
set behind a `CURRENT` pointer (`bcir-training/catalog/v4`), postings on indexed
columns with exact per-value and pairwise joint statistics, packed `<q` numeric
columns with a sorted index and per-part zone maps, a predicate language of ten
operators whose legality is decided by column role alone, a planner
(`plan.candidates / choose / explain`) that refuses by four structural rules
before pricing on the `bcir.kbcir.cost.CostVector`, and an embedding set
(`bcir-training/embedding-set/v1`: manifest, `index.jsonl`, `vectors.f32`,
`vectors.q15`, `squares.u32`, four digests) bound to the catalog by row order.
**The hybrid path already runs end to end**: `relational.resolve_selection(catalog,
where)` → `Selection.rows` → `bcir_native.q15_topk(query, codes, rows=, dim=,
top_k=, eligible=rows)` → `catalog.fetch(rows)`, priced and explained by
`plan.py` (`search_chunks.py:877, 441-448`; `db.retrieval.eligible` wraps the
same `resolve_selection` for other callers). UC-1a adds block lookup and
UC-3a/b provide a relational character table with immutable snapshots.
Character vectors, exact fusion of two rankings and a Unicode-versioned
provider remain work for §2 and §6.

## 2. The hybrid SQL/vector lookup at inference time — the mathematical schema

The lookup is not a new engine. It is the database rail of §1.4 run over the
Unicode character table (and, later, the lexical-graph tables), with the
vector stage expressed through the kernel that already exists and the three
algorithmic engines folded into *stored columns* at ingest, so that at query
time they are ordinary predicates and never code. Every statement below is one
a gate can check; §6 names the slice that checks it.

### 2.1 The request

A lookup is a request `Q = (P, q, k, F, Θ)`:

- **`P`** is a conjunction of `column op value` terms in the grammar of
  `plan.parse_predicate` over the character table `U` — the ten operators of
  `TRAINING_LANGREF.md` §5, unchanged, with legality decided by column *role*
  alone, using the catalog's declared table. A measurement has no equality operator,
  so equality on a code point is spelled as a closed interval,
  `code_point>=N AND code_point<=N`, which `plan.ranges` folds to one interval
  and `Catalog.seek_range` answers exactly.
- **`q`** is an ordered tuple of `(space, vector)` pairs. A *space* names one
  embedding set (`bcir-training/embedding-set/v1`) bound to the same catalog
  generation as `U`; the *vector* is `int16^{d_s}` with every code in
  `[-32767, 32767]`, produced by that set's own `embed_chunks.Provider`
  (name, revision, dim read off the provider object, as the manifest rule
  requires). One pair is the common case; two pairs — the stroke space `A` and
  the radical space `B` — are the Han case.
- **`k`** is the requested count, `1 ≤ k`.
- **`F`** is the fusion rule when `|q| = 2`, one of `cascade(b)` or `sum`
  (§2.4). Fusion is part of the *request* because it changes the answer; a
  plan may never choose it.
- **`Θ`** is `bcir.kbcir.cost.Theta` — live pressures in `0..100`. It is a
  **pricing input only**: `plan.legality` takes no `Θ` and gains none. The
  witness is that the legal set and every refusal string are identical under
  `Theta.cool()` and `Theta.hot()`.

The invariant that makes the lookup a *database* operation rather than a
model: **every legal exact plan for `Q` returns the same sequence of
`(row, distance)` pairs.** Plans differ in cost; the answer is a function of
`Q` and the generation alone.

### 2.2 Relations, rows, and the eligibility mask

The Latin-stage character table is a declared `schema.Table` (`UNICODE_TABLE`, row
schema `bcir-training/unicode-character/v1`, UNICODE_ROADMAP §5.2), built by
`catalog.build(chunk_dir, table=UNICODE_TABLE)` into the same six artifacts and
published as an immutable generation `G` per version, repertoire, pins and
schema ([UC-3b](UNICODE_LANGREF.md#6-profile-bound-generations)). A release
number or catalog ID alone cannot identify the inputs: a pin-only update
changes `G` without changing a single row. Use the full generation digest
in a replay record and retain one snapshot across selection and retrieval.
`N = rows_total(G)`. Row order is **one** function, imported by every writer:

```
unicode_row_sort_key(record) = (code_point,)
```

so row `i` is the `i`-th assigned code point in numeric order, and row `i` of
every embedding set bound to `G` is that same character (`search_chunks._same_rows`,
checked per set).

Relational selection is `plan.select(catalog, P)`:

```
E(P) = { i ∈ [0, N) : row_i ⊨ P }
```

computed exactly — postings intersection for indexed terms, `seek_range` for
numeric intervals, existential comparisons, `!=` as complement — while the
*estimate* is computed first from statistics and may be a bound. "Pricing may
use a bound; answering never does" (`plan.py`) is preserved verbatim: the price
reads `Selection.admitted`, the kernel reads the mask. The mask is

```
m = 1_E ∈ {0,1}^N        m = bcir_native.eligibility_mask(N, E)
```

one byte per row; a row outside `[0, N)` is a refusal before the kernel sees it.

### 2.3 Distances and the single-space rank

For a set `s` with codes `V_s ∈ int16^{N×d_s}` (`vectors.q15`, little-endian,
`-32768` forbidden, produced by `embed_chunks.quantize_q15` with the
repository's half-away-from-zero rounding):

```
d_s(i) = Σ_{j<d_s} (q_s[j] − V_s[i,j])²                       (uint64, exact)
```

Because `d_s ≤ 4096 = BCIR_AI_MAX_DIMENSION` and every difference is at most
`65534`, `d_s(i) ≤ 4096 · 65534² < 2^64`: the sum never wraps, which is what
makes `reference == native` a **bit-equality** gate rather than a tolerance.

```
TopK_s(E, k) = the first min(k, |E|) elements of E under the total order (d_s(i), i)
```

That is literally the contract of `bcir_ai_q15_topk` ("sorted by distance,
then index"; fewer than `top_k` when the mask admits fewer). Since `i` is
catalog row order, **ties break by ascending code point** — the ranking is a
function of the artifacts alone. (The kernel header's remark about SHA-256
order describes its optimization-memory caller; the Unicode sets store
code-point order, and the LangRef says so where the set is declared.)

### 2.4 Sharding above the kernel's ceiling, and fusion of two spaces

`BCIR_AI_MAX_PATTERNS = 65536` rows per call, and the 17.0 repertoire exceeds
it (a fact the pin gate asserts, not this sentence). A set is therefore stored
as shards `S_1..S_r` of at most 65536 contiguous rows in row order, and

```
TopK_s(E, k) = first k of  ⋃_j TopK_s(E ∩ S_j, k)   under (d_s, i)
```

with each shard's mask slice passed to its call and every returned index
offset by the shard base before the merge. The identity is exact: any element
of the global top-`k` is in the top-`k` of its own shard, because a row that
beat it within the shard would beat it globally. The reference backend computes
the unsharded set in Python and the parity gate compares `(i, d)` pairs exactly.

Two spaces per row are joined by **nothing but the row index** — the rail
joins no two sets, and this design does not ask it to. The two fusion rules,
neither learned and neither weighted:

```
cascade(b):  F(Q) = TopK_B( TopK_A(E, min(b·k, |E|)),  k )
sum:         F(Q) = first k of E under ( d_A(i) + d_B(i),  i )
```

`cascade(b)` masks the second pass to the first pass's global survivors.
The request fixes a positive integer breadth. The registered Track 1 recipe
`LookupRequest.cascade` pins b = 8. The direct constructor preserves b = 1
when omitted. The first stage ranks by
`(d_A, i)`. The second reranks just those survivors by `(d_B, i)`. `sum` is exact integer
arithmetic in mixed units (the two spaces have different dimensions) and says
so; its native form needs every `d_B(i)` for `i ∈ E`, so it is legal on the
native backend only when `|E| ≤ BCIR_AI_MAX_TOP_K = 1024` (the reference
backend has no such bound). Any other arithmetic across spaces is refused.

### 2.5 The Q8 view: rank-then-filter, priced for what it scans

`bcir_ai_q8_rows_dot_f64` takes no mask. Under the Q8 view

```
score(i) = Σ_j h[j] · (code_{ij} · 2^{e_g(j)})     (f64, ascending j)
R_q8 = first k of E under (−score(i), i)   after scoring all N rows
```

it is lossier by construction, is refused under `Objective.EXACTNESS`, and is
charged `rows_total` on `compute` and `k × accuracy_penalty_per_result` on
`accuracy` exactly as `plan.price` charges it today. It is a candidate for
requests that permit an inexact ranking, never a fallback, and no gate asserts
that its ranking equals the exact one — how often it agrees is measured and
reported, not assumed.

### 2.6 The engines are columns at ingest, and callbacks in search

The three algorithmic engines run at **ingest** (`training/tools/unicode/`,
UNICODE_ROADMAP §6) and produce stored columns of `U`; a plan reads columns and
never runs an engine.

| Engine | Stored columns (role) | Exact query it enables |
|---|---|---|
| UTS #10 | [UC-5](UNICODE_LANGREF.md#8-default-collation): numeric `uca_primary`, `uca_secondary`, `uca_tertiary` and indexed `uca_variable` (UNICODE_ROADMAP §5.2) | A primary range retrieves first-weight candidates. Distinguish expansions inside a tie using the complete key: for example, a and æ both begin at 9196. Compute level distances for the training target from full keys, never the four projected columns alone. |
| UTS #39 | [UC-6a](UNICODE_LANGREF.md#9-confusables-and-identifiers): numeric `confusable_class` (minimum scalar with this logical key), indexed `identifier_status`, projected `identifier_type` set | Use two binary searches on a closed interval to retrieve singleton candidates. Compare whole keys for strings such as `rn` and `m`; preserve original IDs and spans. Class membership does not establish identifier eligibility. |
| UTS #46 | [UC-6b](UNICODE_LANGREF.md#10-idna-and-punycode): `idna_status` (indexed, domain `{valid, ignored, mapped, deviation, disallowed}` — the five statuses since UTS #46 revision 31; `UseSTD3ASCIIRules` is a validity criterion, not a status); `idna_mapping` (text, materialized, never filtered) | Status filters narrow candidates. Nontransitional processing preserves deviations; validate the whole domain with the shared engine. |

The *string-level* engines — the full multi-level sort key of a string, the
skeleton of a string, `ToASCII`/`ToUnicode` of a label — are not columns. They
are the `verify` callbacks of `bounded_reasoning_search(prompt_ids, budget,
propose, verify)`: the model proposes, the engine verifies, and acceptance is
a verdict of the engine, never a score. A verify closure is built from the
loaded generation, refuses to be built from the host's `unicodedata`, and
records the generation digest in the search report.

### 2.7 Legality — structural rules, appended, none of them a number

`plan.LEGALITY_RULES` is a tuple of rule names, extended append-only; every
existing caller of `plan.legality` is unchanged because the new parameters are
keyword-only with defaults. A rule is a property of the plan and the artifacts'
manifests; none reads a measurement or `Θ`.

| Rule | Refuses |
|---|---|
| `exactness` (existing) | a backend outside `EXACT_BACKENDS` under `Objective.EXACTNESS` |
| `availability` (existing) | a backend whose library did not load — kept as a candidate and marked illegal with the `availability` refusal so `explain` can show it (`plan.py:1131-1134`); `BackendUnavailable` is the verifier's honest skip, not the planner's |
| `coverage` (existing) | a selection naming a row outside `[0, rows_total)` |
| `materialization` (existing) | a text reading that contradicts the request |
| `binding` | a space whose `ids[i] ≠ catalog.ids[i]` for some `i`, or whose set was built from another corpus digest |
| `space` | a query vector whose provider `(name, revision, dim)` is not the set's manifest `(model, revision, dim)` |
| `generation` | a plan whose catalog, sets, projection tensor (§2.9) or engine pins name different generations |
| `bounds` | a call with `pattern_count > 65536`, `dim > 4096`, `k ∉ [1, min(1024, N_shard)]` (a `k` above `\|E\|` is a clamp — fewer rows come back, as §2.3 states — never a refusal), or a Q8 view over `N·dim > 2^26` — kernel limits as refusals *before* cost, so the same request can never reach C as a `KernelRejected` |
| `fanout` | `sum` on `native`/`both` when `\|E\| > 1024`; `cascade(b)` when `b·k > 1024` |
| `engine` | a predicate on an engine column that the generation did not store, or any plan that would compute an engine value at query time |

Each rule lands with one fixture request that trips exactly it and no other,
and the RED witness runs the fixture against the unextended `legality()`,
where it is reported legal.

### 2.8 Cost — the twelve axes, and which numbers are exact

Every legal candidate is priced on `bcir.kbcir.cost.CostVector` by `plan.price`,
extended for the second call and the shards:

| Axis | What is charged | Exact / modeled |
|---|---|---|
| `compute` | `kmacs = ⌈scan_rows · dim / 1024⌉` per call (`scan_rows = \|E ∩ S_j\|` per shard; `b·k` or `\|E\|` for the second call; `rows_total` for the Q8 view) × `ns_per_kmac[backend]` | count exact; ns modeled (`plan.py` labels its constants modeled, class `wall`, never gating) |
| `memory` | `scan_rows · dim · 2` code bytes + `N` mask bytes per masked call + `k · 1024` seek bytes | byte counts exact; the unit modeled |
| `compile` | `ns_load_cached_kernel` or `ns_compile_kernel` for compiled backends | `kernel_cached` is an exact fact from the build stamp; ns modeled |
| `accuracy` | `0` for exact backends; `k · accuracy_penalty_per_result` for the Q8 view | modeled |
| `verification` | `\|E\| · verification_units_per_row` for `both` | modeled |
| `fabric`, `sync`, `reliability`, `security` | zero, left zero rather than invented | — |
| `thermal`, `power`, `contention` | zero from `price`; `Θ` enters only through `CostVector.couple(theta_factor(Θ))`, using the [SLM-2 factors](tools/unicode/LOOKUP.md) with identity `256 = ×1.0` — coupling scales an axis, it cannot create a price on a zero one | modeled |

`plan.choose(plans, Objective)` minimizes the objective's axis; `plan.explain`
prints every candidate's per-axis and scalarized cost. The chosen plan is the
cheapest *legal* plan under a modeled price — TMSAO-4 — and every
`(Q, Objective, availability)` decision the SLM depends on is pinned in the
plan baseline (`training/plans/baseline-v1.json`, `plan_baseline.py`) so that a
constant change that reorders plans is a reviewed diff, not a silent reorder.

### 2.9 How the model asks: a frozen query projection

The model's hidden state `h ∈ f64^{d_model}` (from `HostedLlama.hidden_states()`
or the laboratory model's equivalent) becomes a query vector through a frozen
projection `T_q^s` per space:

```
u = q8_rows_dot(h, T_q^s)          (bcir_native.q8_rows_dot; T_q^s a BCIRQ8 tensor, d_s rows)
q_s = quantize_q15(u / ‖u‖)        (embed_chunks.quantize_q15)
```

`T_q^s` is learned at L2 (`train_embedding_distillation` over
`relational_embedding_targets`, the existing frozen-Gram distillation) and
frozen into the generation with its SHA-256; a projection whose row count is
not `d_s`, or whose digest is not the generation's, is refused by `space` and
`generation`. The projection uses `q8_rows_dot` and the Python Q15 quantizer
exactly because those are what exist — the roadmap does not assume a C Q15
quantizer or a wrapped `q8_matvec`.

### 2.10 The certificate: a DER lookup envelope

Because the retrieval-augmented loss (§5, phase 3) must be replayable, every lookup
the training stack consumes is recorded as a `LookupEnvelope`: a DER-encoded
record on the existing [BCIR-Unicode](../bcir/asn1/BCIR-Unicode.asn1)
arc `{ 1 3 6 1 4 1 62596 5 }`, extended append-only by SLM-4,
carrying the generation id, the catalog and set digests, the request, every
candidate with its `legal`/`refusal` verdict and its 12-axis modeled cost, and
the selected plan — content-addressed over inputs only, so it replays
byte-identically on another host. DER out, BER in; laws A1–A5; a measured
sidecar, if a calibration run produces one, lives outside the digest and is
labeled measured. The envelope records legality separately from cost, which is
the `selection_envelope` pattern of `bcir/asn1/manifest.py` applied to a
lookup.

### 2.11 Placement, restated for the lookup alone

- **L0** (`runtime/c/bcir_llama.c`): nothing — no catalog read, no postings, no
  `q15_topk` call. The lookup's result reaches the decoder only as prompt ids
  assembled before `bcir_llama_generate_greedy` runs. Witness: a grep of
  `runtime/c` for lookup symbols outside `bcir_ai_kernels.*`, in the style of
  `check_memory_discipline.py`.
- **L1** (`training/tools/unicode/lookup.py` through `bcir_native`): the
  planner, the frozen Q15 shards, the frozen projection, the engine columns,
  the pinned `b`, the `CostModel` and factor tables. Everything here is exact
  integer arithmetic or frozen Q8/Q15 data.
- **L2**: the hosted model and the projection student; the plan baseline as a
  replay gate; `bounded_reasoning_search` with engine callbacks.
- **L3**: changing `b`, any cost constant, the factor table, promoting a
  learned set past `LEARNED_EMBEDDING_GATE.md` (STOP today), re-pinning a
  Unicode version.

## 3. The token-level data pipeline

### 3.1 What a token is, and what travels beside it

The SLM's tokens are the repository's own byte-fallback BPE ids, under a new
schema `bcir.byte_bpe.v2`, and **beside** every token travels a row of exact
character features read from the Unicode generation. The tokenizer stays a
tokenizer; the substrate is a side channel bound to it by content address. This keeps two distinct existing byte contracts:
`token_source_from_corpus` records `sha256(to_json() + "\n")` in
`CorpusManifest.tokenizer_sha256`. The lab builder writes exact canonical
JSON without LF and uses that file's digest (`BytePairTokenizer.digest`)
in the model card and BCIRQ8 header. Both cover the generation; compare
each against its own bytes. The record profile is one F1 candidate.

The v2 **base** shipped in UC-7 changes only normalization. It has exactly
the v1 keys and does not guarantee aligned spans. SLM-1 adds a distinct
**record profile** with all three additional fields together, gated by
the record interface. Keep the base readable as a base and refuse it at
that interface. Never infer alignment or fabricate a record digest.
The target record profile differs from v1 in these four ways:

| Field | v1 | v2 |
|---|---|---|
| `normalization` | `"NFC+LF"` (tables unrecorded) | `"NFC+LF@<ucd_version>:<generation digest>"` — normalization by the generation's tables (UNICODE_ROADMAP §8), never the host's |
| `alignment` | absent (merges may split a scalar) | `"scalar"`: no merge crosses a code-point boundary, admitted by `canonical_substring_candidate` at training time and gated at load |
| `records` | absent | the SHA-256 of the generation's `records.der` (§3.2) |
| `control_tokens` | absent | the curriculum's control tokens (§5), ids allocated *after* the merges (`260 + len(merges) + i`), so v1's byte and merge ids are untouched |

The special-id layout is v1's — `<pad>=0, <bos>=1, <eos>=2, <unk>=3`, bytes at
`4..259`, merges from `260` — because that layout is the one the
checkpoint/export/BCIRQ8 chain already carries; `<unk>` is never emitted. The
curriculum's control tokens (`[REGISTER: …]`, `[CADENCE: …]`, §5) are *not*
appended to `special_tokens`: v1 derives every byte id as
`byte + len(special_tokens)` (`bpe.py:22, 95`), so one more special would shift
all 256 byte ids and every merge id. They are the fourth v2 field,
`control_tokens`, with ids allocated after the merges, atomic and never split. The two other layouts the
tree carries (`ByteVocabularySpec`: bytes `0..255`, `bos 256 …`; the hosted
gate: `unk 256, <s> 257 …`) are a finding this roadmap records and SLM-11
resolves with one declared `SpecialLayout` registry of the three frozen layouts, imported by
every rail (L14), not
by this tokenizer silently adopting a fourth.

### 3.2 The character record and its serialization

[UC-8a](UNICODE_LANGREF.md#12-der-character-records) implements the
[exact module](../bcir/asn1/BCIR-Unicode.asn1). The earlier design sketch
below shows one record per admitted character. The implementation reserves
tag 13 for Han, keeps an optional name, and adds aliases, simple case
mappings and property bits to preserve every queryable value.

```
UnicodeCharacterRecord ::= SEQUENCE {
  codePoint        [0] INTEGER (0..1114111),
  generalCategory  [1] ENUMERATED { ... the 30 UCD values ... },
  script           [2] INTEGER,             -- index into the generation's script table
  block            [3] INTEGER,             -- index into Blocks.txt order
  ccc              [4] INTEGER (0..255),
  bidiClass        [5] ENUMERATED { ... },
  decomposition    [6] SEQUENCE OF INTEGER OPTIONAL,   -- canonical mapping, code points
  decompositionType[7] ENUMERATED { ... } OPTIONAL,
  numeric          [8] SEQUENCE { num INTEGER, den INTEGER } OPTIONAL,
  uca              [9] SEQUENCE { primary INTEGER, secondary INTEGER, tertiary INTEGER, variable BOOLEAN },
  confusableClass  [10] INTEGER,
  identifier       [11] SEQUENCE { status ENUMERATED {...}, type BIT STRING },
  idna             [12] SEQUENCE { status ENUMERATED {...}, mapping SEQUENCE OF INTEGER OPTIONAL },
  han              [13] SEQUENCE { radical INTEGER, residualStrokes INTEGER, totalStrokes INTEGER } OPTIONAL,
  age              [14] SEQUENCE { major INTEGER, minor INTEGER },
  name             [15] UTF8String
}
```

The exact module — component tags, enumerations spelled from
`PropertyValueAliases.txt`, and the OPTIONAL/DEFAULT discipline R24 checks —
is the wire contract for that projection. It is encoded with
`Module.encode` (DER, canonical), decoded by `Module.decode` (DER by default,
BER accepted), and the generation's `records.der` is a DER `SEQUENCE OF` in
code-point order whose SHA-256 is `records_sha256` in the generation manifest.
The record is the source; the catalog's JSONL row is `row_of(record)`, a
declared projection (UNICODE_ROADMAP §5.1): every row column is either the
conversion of one record field (`decomposition` as `"0041 0301"` from the
`SEQUENCE OF INTEGER`, `numeric_num`/`numeric_den` from the nested rational,
`identifier_type` as the sorted names of the set bits) or a derived index
column computed from the record alone (`record_id`, `source_path`,
`utf8_length`, the boolean columns from `properties`). The gate asserts
`row == row_of(decode(records.der)[i])` for every row (two rails, one truth),
and the projection's column list is reconciled against the declared schema
both ways.

Why DER for the pipeline and JSONL for the catalog: the tokenizer lives in
`bcir/` (`bcir.kbcir.sequence_interfaces`, `bcir.hosted.training.bpe`) and
`bcir/` may not import `training/`. The record therefore crosses as **bytes
with a canonical form** that `bcir`'s own DER decoder reads and digests (laws
A1–A5), and later a C twin can read the same bytes. The catalog reads JSONL
because that is what `catalog.build` reads.

The record table needed at tokenization time is a **generation-tagged build
product** (`unicode-records-<generation>.der`), loaded by path and refused on
digest mismatch — never committed, like BCIRQ8 weights. A fixture of a few
hundred Latin records ships as package data so the contract's tests run from
the installed wheel (L21) without the full table.

### 3.3 From bytes to tokens with features

[UC-8b](UNICODE_LANGREF.md#13-grapheme-and-word-boundaries) exposes default
grapheme and word boundaries through `unicode_segment.packaged()`. Each
offset describes its own input. If normalization changes the length,
SLM-1 must retain the mapping back to raw spans. The character lookup
must check the generation's `records_sha256` and handle missing records
outside the Latin stage explicitly. The installed sample is for tests.

```
bytes  --strict UTF-8 (decode_raw_bytes(errors="strict"), then encode_raw_sequence(str);
        encode_raw_sequence copies bytes input unvalidated, so the decode is SLM-1's)-->  scalars with spans
       --NFC by the generation's tables (UC-7)-->                      normalized scalars
       --record lookup by code point in records.der-->                 records (unassigned: refused,
                                                                        or a declared 'unassigned' record kind
                                                                        under an explicit policy flag; PUA likewise)
       --scalar-aligned BPE (v2)-->                                     token ids over the normalized bytes
       --per-token reduction-->                                         one feature row per token
```

The per-token feature row is a pure function of (token byte span, the records
of the scalars it covers) and is byte-exact reproducible:

```
feature(t) = ( gc(first scalar), script(t) or MIXED, block(first), max ccc,
               uca_primary(first), confusable_class(first), worst idna_status,
               han(first) if any, n_scalars(t) )
```

Because merges are scalar-aligned, every token covers whole scalars and the
"first scalar" is well defined; a v1 tokenizer, which may split a scalar, is
refused by the interface with a message naming `alignment`. The proposal's
tabular record `[Unicode Category, UCA Key, Root ID, Derivational Suffix,
Grammatical Case]` is this row joined with the lexical-graph tables of §4.4;
before those tables exist the row carries the Unicode columns alone, and that
is what the phase-1 curriculum trains on.

The whole pipeline is one new dependency-free contract,
`UnicodeRecordInterface` in `bcir/kbcir/sequence_interfaces.py`, with a hosted
twin that materializes feature tensors; it is a *member* of the sequence-interface
portfolio and carries the portfolio's multi-objective evidence (exact round
trip, fertility, fragment rate) rather than a single "best tokenizer" score.

### 3.4 Provenance, end to end

| Digest | Where it is recorded | What it vouches for |
|---|---|---|
| generation id `g-<digest16>` | `generations.publish` manifest | the vendored pins, the row set, `records.der`, every engine column |
| `records_sha256` | generation manifest; `bcir.byte_bpe.v2` `records` field | the DER record table the tokenizer reads |
| `tokenizer_sha256` | `CorpusManifest`; BCIRQ8 header bytes 184..216 | the v2 JSON, which now names the generation and the record table |
| `policy_sha256` | `DataPreparationReport` (= `DataPreparationSpec.digest`, `data.py:90, 215`) | the corpus cleaning policy, now including the generation digest |
| stage digests | `TrainingPipelineLedger` (`data`, `tokenizer`, and the new `prealign` stage) | every curriculum input |

A model whose tokenizer names generation `g₁` cannot be evaluated over
features from `g₂`: the interface refuses the mismatch, and the envelope of
§2.10 records which generation answered every lookup.

### 3.5 What the C side needs, and when

Today the C decoder consumes ids and carries a `tokenizer_sha256` it does not
verify. Nothing in this roadmap changes that: the SLM's inference with
features runs in the hosted laboratory, and the stable C decoder is untouched.
The day a C consumer of records exists — a decoder taking feature inputs — the
record lookup gets a freestanding C twin (a DER reader over `records.der` and
a binary search by code point, in the memory class the consumer dictates),
gated by parity against the Python decoder, exactly as every other twin here
was landed. Until then it is declared, not built, and the roadmap says so.

### 3.6 The byte-native alternative

If a later decision prefers the byte-native laboratory as the SLM body, the
same records serve it through `BytePatchSpec.method = "grapheme"`: patch
boundaries from the generation's UAX #29 tables (UC-8) instead of byte
indices, with the record row attached per patch. `encode_raw_sequence` already
refuses normalization and records spans; the only addition is the boundary
policy. This is one slice (SLM-7b) and is not on the critical path.

## 4. The model mechanisms, wired into the laboratory

None of the four mechanisms touches `DecoderSpec`, BCIRQ8, or the standalone C
decoder. They live where the tree already keeps research architectures — the
dependency-free contracts in `bcir/kbcir/` and their import-quarantined hosted
twins — and the promotion of any of them into the stable path is a separate,
later gate (§9).

### 4.1 Tabular pre-alignment: feature embeddings and the router

The feature row of §3.3 becomes model input through a `FeatureEmbedding`
module of the laboratory model: one learned embedding table per categorical
column (general category, script, block, IDNA status, identifier status),
summed with the token embedding; numeric columns (`uca_primary`, stroke counts)
enter through a **deterministic** code — the fixed ±1 codebook by bits that
`FrozenTokenCodeSpec` already defines for token ids, applied to the UCA
primary weight — so the collation identity is a fixed geometry the model cannot
unlearn. The "tabular router" the proposal trains first is `HostedSmallModel`
(family `mlp`, `SmallModelSpec`) via `train_small_supervised`, over feature
rows, predicting morphological-compatibility and case-alignment labels derived
deterministically from the tables; it is a confirmation model, gated on
properties, and its weights are frozen targets for the main model's
pre-alignment loss.

### 4.2 Tree-constrained attention

A dependency-free `TreeMaskSpec` in `bcir/kbcir/` follows the one mask seam
the tree has, `ReferenceWindowSpec`: given `head[i]` for each token (the
dependency parse) and a depth budget `h`,

```
visible(i) = { i } ∪ ancestors_h(i) ∪ descendants_h(i) ∪ specials
additive_mask(L)[i, j] = 0 if j ∈ visible(i) else −1.0e30
```

materialized by the hosted `_mask()` and passed as `attn_mask` to
`_AdaptiveAttention.forward` for the first `n_tree_layers` layers; the
remaining layers use the reference-window mask. For decoding, `visible(i)` is
intersected with `j ≤ i` — a tree edge into the future is not a legal
dependency at generation time. The admitted set is gated against a reference
walker over the parse; the RED witness drops the depth bound.

### 4.3 Recursive composition

```
h_node = tanh( W_merge [h_left ‖ h_right] + b )
```

applied bottom-up over the parse in post-order, batched by tree level. `tanh`
is in the closed primitive set of the dependency-free autodiff
(`bcir.kbcir.autodiff.Tape`), so the cell's gradient exists on the oracle rail
and the hosted twin is gated against it (the E4 recurrent-cell precedent, the
`bcir_train.c` tolerance discipline). The composed phrase vector is an
auxiliary input to the pre-alignment loss and to a root-prediction head over
`hidden_states()` (the `HostedRewardModel` pattern: a `Linear` head, deep-copied
policy).

### 4.4 The lexical graph as tables

The proposal's four tiers — root core, morphology, drift and calque, lexical
field — are relations, and they are declared as tables of the same rail:
`roots(root_id, form, gloss)`, `derivations(lemma, root_id, suffix, stratum)`,
`edges(src_lemma, dst_lemma, kind ∈ {cognate, doublet, calque, field})`. Each
is a declared `schema.Table`, published as a generation, queried by the same
planner, and its edges become exact targets for `relational_gram_loss`. The
graph-walk tuples of curriculum phase 3 are generated from these tables by a
deterministic query generator (the `build_eval_queries.py` pattern). What the
tables are *filled from* is the open question §9 records: no open etymological
dataset with roots, sound laws and strata is named here, and the slice that
fills them begins with a GO/STOP note on a source.

## 5. The curriculum, mapped onto the stages that exist

The proposal's four phases become four ledger stages of the existing
`TrainingPipelineLedger` DAG, each a `StageTrainSpec` with its own content
address. Two of them need the ledger extended, and SLM-7 and SLM-11 declare
that extension as a deliverable: `_PIPELINE_STAGES` is a closed set with
hard-coded parent rules (`pipeline.py:14-27, 88-119` — `sft` is valid only
with `parents == ["pretrain"]`), so the `prealign` kind, a chained `sft` whose
parent is an `sft`, and an input-digest staleness check are append-only
additions to the DAG, each with its own RED:

| Proposal phase | Objective | Data it consumes (all content-addressed) | Stage kind and where it plugs in |
|---|---|---|---|
| 1 — Orthographic and radical grounding | character composition, stroke logic, symbol mechanics | the Unicode character table (UC-2..UC-5), the record stream of §3, operator truth tables generated from `PropList`/`Math` properties | a **pre-alignment stage** (new kind in the ledger DAG) training the tabular router of §4.1 against exact targets; loss = cross-entropy over record columns, plus a **collation-distance loss** whose target is the exact level-1/2/3 key difference (UNICODE_ROADMAP §6.2) |
| 2 — Morphological tree induction | affixes, dependency structure, root families | lemmatized text with dependency trees (an admitted external corpus, provenance-pinned, cache-only), the lexical-graph tables of §4.4 | `train_sft` over the adaptive laboratory model with the **tree mask** of §4.2 and an auxiliary **root-prediction head** on `hidden_states()` |
| 3 — Relational graph traversals | semantic radiation, doublets, analogies | graph-walk tuples generated from the lexical-graph tables by a deterministic query generator (like `build_eval_queries.py` builds the retrieval evaluation) | `train_sft` with the **retrieval-augmented loss** — next-token cross-entropy given the prompt plus the rows the §2 lookup returns under the phase's predicate, every lookup recorded as a `LookupEnvelope` (§2.10) so the loss is replayable — and `relational_gram_loss` over frozen graph-edge targets |
| 4 — Compositional styling and rhetoric | cadence, register, argument | stratified multi-register text (admitted, pinned) | `train_sft` / `train_dpo` with prefix control tokens (`[REGISTER: …]`, `[CADENCE: …]`) that are the `control_tokens` of the tokenizer of §3, ids after the merges |

The order is a dependency, not a preference: phase 2 needs the table phase 1
grounds, phase 3 needs the graph phase 2's root head learned to name, phase 4
needs a model that composes. Each stage records its inputs' digests in the
ledger; a stage whose inputs' generation changed is stale and re-runs — the
cached-artifact validity law of the ML roadmap §8.4, applied to a curriculum.

## 6. The build slices

One gateable slice per PR, slice id in the title, RED before GREEN, a fault
entry in `tools/testing/faults/training-slm.json` per new check, exact gate
output in the PR body. Ids are `SLM-n`; Unicode prerequisites are `UC-n`
from [`UNICODE_ROADMAP.md`](UNICODE_ROADMAP.md) §10. Where a slice extends an
existing gate, it names it; where it adds one, the gate joins the CI job that
owns that rail (§10). Every check group named below (`legality`, `pricing`,
`fusion`, `envelope`, `reasoning`, …) is registered in `verify_unicode.py`
(UNICODE_ROADMAP §10 — the SLM's groups are sections of the same gate), listed
in the gates section of `UNICODE_LANGREF.md`, and reconciled both ways by
`verify_unicode_langref.py`; a group the LangRef does not list is a gate
failure (L15).

### SLM-1 — the record interface and `bcir.byte_bpe.v2`

The [paired B1 study](tools/slm/README.md) exercises this interface in
the offline laboratory on three seeds. Its scalar tokenizer, raw spans,
DER features, model input and KV path are reproducible study components.
The installed interface, wheel fixture, general-purpose control-token
handling and training ledger remain open. The [study protocol](tools/slm/protocol.json)
defines the comparison. Only identical examples, clocks and metric
definitions support a direct comparison with another runner.

The [UC-8b native port](../docs/research/BCIR_UNICODE_NATIVE_UC8.md) merged in #850.
Freeze the UC-8b receipts for the §7 controls while UC-9 and database
work proceed separately. Run the unchanged Python pipeline first. For a
native comparison require the same corpus, merges, IDs, batches and spans
before changing a feature or architecture. The port times preprocessing
only. The raw-to-normalized alignment proof still belongs to SLM-1.

`UnicodeRecordInterface` in `bcir/kbcir/sequence_interfaces.py`: strict UTF-8
through `encode_raw_sequence`, NFC by the generation's tables, record lookup in
`records.der`, scalar-aligned BPE under the v2 record profile, one feature row per
token (§3.3). The v1 layout of specials is kept; `from_json` refuses v1 for
this interface by name (`alignment` absent). A Latin fixture of records ships
as package data so the tests run from the wheel.

*Payoff:* every token the SLM sees carries exact, versioned character features,
and the tokenizer's digest names the tables that normalized it.
*Gate:* exact round trip over a corpus containing every admitted block; no
token span splits a scalar; the feature row of every token is a function of
the record table (two builds, two hosts, byte-identical); a v1 tokenizer is
refused with `alignment` in the message; a generation-digest mismatch between
the tokenizer JSON and the record table is refused. *RED:* drop the
`canonical_substring_candidate` admission — a merge crosses a scalar and the
alignment gate fires; point the JSON at a stale generation — the digest gate
fires. *Depends on:* UC-7, UC-8.

### SLM-2 — the lookup request, six appended legality rules, and the price

**Complete.** [LookupRequest, examples and reproduction](tools/unicode/LOOKUP.md)
cover the six appended [structural rules](TRAINING_LANGREF.md#71-legality-decided-first-and-never-from-a-measurement).
Protected lookups resolve the [source registry](TRAINING_LANGREF.md#source-registry)
before pricing, apply the mask during scoring, and recheck before delivery.
A missing grant yields no rows. Stale receipts fail even for ID-only answers.
SLM-4 commits to this proof and repeats authorization at replay.

The `legality` and `pricing` groups exercise six isolated refusals, the
unextended planner as a negative control, per-call costs, temperature
invariance and plan drift. The [baseline](plans/baseline-v1.json) pins
168 additional decisions. Nine legality and five price mutations each
tripped the intended gate. The native database gate joins an actual
embedding set to the catalog and checks masked Q15 parity. Use the
[joint tracker](../docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#database-delivery-tracker)
for the completed [Greek transfer](tools/slm/UC9_RESULTS.md) and [Cyrillic transfer](tools/slm/UC9_CYRILLIC.md).

### SLM-3 — exact fusion: shards, cascade, sum

**Complete on synthetic sets.** [SLM-3](tools/unicode/LOOKUP.md#exact-shard-fusion)
merges native shard prefixes by integer distance and global row. It
repartitions cascade survivors on the second grid and joins sum by ID.
The differential checks each merged order against the unsharded scan.
`verify_langref.check_constants` pins the Track 1 breadth.

The [fusion group](tools/unicode/fusion_checks.py) checks all 2,688
small mask/k/ordering combinations and 68 boundary cases against a
separate full sort. Nine injected faults include dropping a shard mask
and translating an offset incorrectly. Revoke between passes after a
successful protected read and require no second call. UC-10 still owns
the persistent shard format, ID binding and real Han providers.

### SLM-4 — the `LookupEnvelope`, DER out, BER in, replayed

**Complete on the hosted path.** [Record and replay](tools/unicode/LOOKUP.md#replay)
use the append-only `BCIR-Unicode` root specified in §2.10 and the
[X.690 ABI](../docs/BCIR_ASN1_X690_ABI.md). The service recomputes
every candidate before executing and checks realization before delivery.
The current registry can refuse an otherwise valid historical certificate.

*Payoff:* every lookup the training stack consumed can be replayed on any host
and refused if the generation moved.
*Gate:* check group `envelope` — DER re-encodes byte-identically from its own
decode; a BER encoding decodes and replays; replay on a second build directory
reproduces the selected plan and every candidate verdict; R24 static rules
pass on the module. *RED:* flip the `legal` bit of one candidate in the DER —
replay fails naming that candidate; reorder two components — the canonical
re-encode differs. *Depends on:* SLM-2 and SLM-3.

### SLM-5 — the frozen query projection and the L0 witness

**Complete for a frozen head.** [Projection and placement](tools/unicode/LOOKUP.md#projection)
cover deterministic replay, the hosted request and a learned fixture.
[Distillation](tools/slm/distill_projection.py) measures class transfer separately
from exact projection and retrieval. This leaves multilingual quality open.

`T_q^s` as a BCIRQ8 tensor learned by `train_embedding_distillation`, frozen
with its digest into the generation; `query_projection.project(h, T_q)` via
`q8_rows_dot` + `quantize_q15`; the hosted call site; a witness that
`runtime/c` contains no lookup symbol and that nothing in the lookup path
imports `torch`.

*Payoff:* the model asks the database with the kernels that exist, and the hot
path stays free of both models and lookups.
*Gate:* projection deterministic across two runs and two hosts (byte-equal
`q_s`); a `T_q` whose row count is not `d_s` is refused by `space`; the grep
witness over `runtime/c` passes, its file set reconciled against
`git ls-files runtime/c` and an empty set refused (L15); `import torch` under `training/tools/unicode/`
is refused by the import witness. *RED:* plant a `bcir_lookup_stub` symbol in a
`runtime/c` fixture — the grep witness fires; add `import torch` to `lookup.py`
in a fixture copy — the import witness fires. *Depends on:* SLM-2.

### SLM-6 — engines as `verify` callbacks in bounded reasoning search

**Complete.** [Verified search](tools/unicode/verified_search.py) uses
`collate / security / idna` closures built from a loaded generation and passed
as `verify` to `bounded_reasoning_search`; a fixture `propose`.

*Payoff:* an accept/reject verdict the model cannot argue with, from the
standard's own algorithms, inside the existing bounded search.
*Gate:* check group `reasoning` — with a fixture proposer emitting one
IDNA-disallowed and one valid candidate, the valid one is selected regardless
of scores (permute the scores; the selection is unchanged); a closure built
from the host's `unicodedata` is refused. *RED:* replace the engine call with
`score > 0.5` in a test double — the permuted-score witness fires. *Depends on:*
UC-5, UC-6.

### SLM-7 — tabular pre-alignment: feature embeddings, the router, the stage

**Complete on UC-8b.** The [paired screen](tools/slm/SLM67_RESULTS.md)
retains direct true features. A [hosted adapter](../bcir/hosted/training/prealign.py)
checks the tokenizer, generation and row digest. The [experiment](tools/slm/prealign.py)
trains the router first and checks exact midpoint resume.

`FeatureEmbedding` in the laboratory model (learned tables per categorical
column; the frozen ±1 code for `uca_primary`); the tabular router as
`HostedSmallModel(mlp)` over feature rows; a new ledger stage kind `prealign`
appended to `_PIPELINE_STAGES` and to the parent rules of
`TrainingPipelineLedger` (`pipeline.py:14-27, 88-119`), the first extension of
that closed set; the collation-distance loss against exact
level-1/2/3 differences.

*Payoff:* curriculum phase 1 exists as a stage with a content address.
*Gate:* the frozen code for `uca_primary` is byte-identical across hosts; the
router's labels are derived from the tables by a deterministic function (two
builds equal); the stage refuses a feature tensor whose generation differs
from the tokenizer's; the existing `--require-torch` gate in the hosted-model
job runs it. *RED:* seed the router's labels from the model's own predictions —
the determinism gate fires; drop the parent rule for `prealign` — a `prealign`
record with a `pretrain` parent is admitted and the DAG gate fires. *Depends
on:* SLM-1.

### SLM-7b — grapheme-aware patching for the byte-native rail (optional)

`BytePatchSpec.method = "grapheme"` from UAX #29 tables; records attached per
patch. Not on the critical path.

*Gate:* every patch boundary is a grapheme boundary per `GraphemeBreakTest.txt`
rules; byte spans reproduce. *RED:* patch on byte index — a combining mark is
split from its base. *Depends on:* UC-8.

### SLM-8 — tree-constrained attention

`TreeMaskSpec` in `bcir/kbcir/` (visible set, additive mask, decode-time
causal intersection) and the hosted `_mask()` for the first `n_tree_layers`
layers of the laboratory model.

*Payoff:* early heads attend along dependencies before attending broadly —
the proposal's mechanism, as a mask the labs already know how to take.
*Gate:* the admitted set equals a reference walker's closure over the parse
for every token; at decode time no visible key is in the future; the
laboratory gate's report is timestamp-free and identical across two one-thread
runs. *RED:* drop the depth bound — the closure differs on any tree deeper than
`h`. *Depends on:* nothing but the laboratory.

### SLM-9 — the recursive composition cell and the root head

`tanh(W [h_left ‖ h_right] + b)` bottom-up over the parse; the oracle cell on
`bcir.kbcir.autodiff.Tape` and the hosted twin gated against it; the
root-prediction head over `hidden_states()`.

*Payoff:* explicit compositionality without a deeper transformer.
*Gate:* hosted gradient matches the oracle `Tape` gradient within the
training-rail tolerance on fixed fixtures; post-order batching gives the same
composed vectors as a sequential walk. *RED:* swap `h_left` and `h_right` in
the twin — the fixture gradient differs. *Depends on:* SLM-8 (the parse
plumbing).

### SLM-10 — the lexical graph as tables

`roots`, `derivations`, `edges` as declared tables of the rail, published as
generations; the graph-walk query generator; the retrieval-augmented loss
consuming envelopes; a **GO/STOP note on the source** written before any
data enters.

*Payoff:* curriculum phases 2–3 have exact targets and replayable retrieval.
*Gate:* every edge in a training tuple exists in the generation; the loss is a
deterministic function of (generation, tokenizer, checkpoint) — two runs equal;
the source's license passes the dependency audit. *RED:* inject an edge absent
from the tables into a tuple — the membership gate fires. *Depends on:* SLM-2,
SLM-4, and the GO decision.

### SLM-11 — the curriculum as ledger stages, and one special layout

Phases 1–4 as `StageTrainSpec` stages in the ledger DAG, which this slice
extends append-only: the chained `sft` parent rule (an `sft` whose parent is an
`sft`, which today's rule `parents == ["pretrain"]` refuses) and the
input-digest staleness check (a stage records its inputs' generation digests
and is stale when any of them changed — no such notion exists in
`pipeline.py`); the reconciliation of
the three special-id layouts into one declared `SpecialLayout` registry —
three named, frozen layouts (`byte_bpe`, `byte_latent`, `hosted_hf`), each
what its spec already declares, no frozen spec changed in place — imported by
`bpe.py`, `kbcir/byte_latent.py` and the hosted gate (L14); the laboratory-scale
end-to-end run in the hosted-model CI job.

*Payoff:* the proposal's four phases are four content-addressed stages that a
stale input re-runs; the tree stops spelling special ids as literals in three places (the three
layouts stay what their frozen specs declare; what goes is the literal, not
the layout).
*Gate:* a stage whose input generation changed is reported stale and re-runs;
one layout module, and a witness that no rail spells a special id literally.
*RED:* hard-code `pad = 0` in one rail — the literal witness fires; drop the
input-digest comparison — a stage whose input generation changed is reported
current and the staleness gate fires. *Depends on:* SLM-7, SLM-8, SLM-9.

### SLM-12 — the evaluation harness

External benchmarks admitted as pinned cache products; the three linguistic
measures built from the lexical-graph tables; the timestamp-free report with
four digests.

*Payoff:* a number that carries its provenance, or no number.
*Gate:* a report without the dataset, model, tokenizer and generation digests
is refused; a benchmark set whose digest changed is refused; the linguistic
measures are gated on properties (every item traces to a table row). *RED:*
drop one digest from the report — the harness refuses to write it. *Depends
on:* SLM-10, SLM-11.

### SLM-13 — GO/STOP: scale, and promotion into the stable path

A written gate, in the style of `docs/BCIR_NATIVE_OBJECT_GATE.md`, with GO
criteria (property gates green at laboratory scale; a measured advantage of the
substrate-fed model over a matched baseline on the linguistic measures, with
provenance; a qualified target with a recorded capability and resource audit) and STOP
criteria (no measured advantage; a mechanism that only works at a scale the
repository cannot run). Only after GO does any mechanism approach
`DecoderSpec` — and then through the labs' promotion order, not around it.

*Gate:* the document carries a claim marker whose predicate
`tools/docs/check_claims.py` evaluates (the way `training/LEARNED_EMBEDDING_GATE.md`
is pinned by `learned-provider-unregistrable`): while the verdict is STOP, no
module on the stable path (`bcir/kbcir/`, `runtime/c/`) imports or names the
laboratory model or the lookup, and every GO measurement is cited by digest.
*RED:* add a laboratory import to a `bcir/kbcir` fixture copy — the claim
predicate fires; drop the marker — `check_claims` reports the document
unmarked. *Depends on:* SLM-12.

## 7. Evaluation

### 7.1 What the December runs change

The comparison below uses the [data manifest](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-asm-xeon-training-study/results/data_manifest.json),
[R0](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-asm-xeon-training-study/results/stage1_r0_recall.json), [R1](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-asm-xeon-training-study/results/stage2_r1_lm_bakeoff.json)
and [R2](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-asm-xeon-training-study/results/stage3_r2_moe_f16c.json) archived in
[Modular-AI #240](https://github.com/Mecca-Research/Modular-AI/pull/240)
at `6c5218f1`. These are historical results from the reported Haswell host,
not runs of the proposed Unicode pipeline. The [BCIR #845 report](../docs/research/BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md)
gives the methods. **Use the archived JSON for timings:** e.g. its H1 B=1
F16C rates are 1296.04 and 470.30 tok/s where the merged text gives 1263.3
and 523.0. Preserve the source revision and engine hash; do not average versions.

R1: ~4.8M parameters, width 192, eight layers, 160 × 1,024 tokens per run,
seeds 101/202/303 after the LR sweep. R2: ~11.5M, width 320, eight layers,
120 × 1,024 tokens, seeds 101/202. BPB = bits per byte (lower is better);
± is between-seed SD. Training is mean tok/s, decode is B=1 F16C tok/s,
state is KiB at 4K. Compare arms **within** a round.

| Round / arm | General BPB | Technical BPB | Train | Decode | State |
|---|---:|---:|---:|---:|---:|
| R1 B0 · GQA | 2.78248 ± .01239 | 3.56711 | 867.2 | 1395.05 | 24576 |
| R1 B1 · gated GQA + QK-Norm | 2.71931 ± .01983 | 3.50938 | 842.2 | 1449.73 | 24576 |
| R1 H1 · Arch-7d | 2.70499 ± .01311 | 3.53847 | 1011.7 | 1296.04 | 3229.5 |
| R1 W1 · rank-2 DeltaProduct | 2.71676 ± .05271 | 3.52031 | 875.9 | 1369.05 | 210 |
| R2 B0 | 2.83093 ± .00223 | 3.62157 | 471.2 | 508.96 | 40960 |
| R2 B1 | 2.78034 ± .01221 | 3.56475 | 455.8 | 530.00 | 40960 |
| R2 H1 | 2.73918 ± .01793 | 3.57719 | 531.0 | 470.30 | 5382.5 |

**Historical #845 decision.** Run H1 (three GDN-2 layers per MLA, Canon and mHC) first
for general text and compact state. Keep B1 for technical text and decode,
B0 for recall and parity. Reserve W1 for a tight state budget; W1 is not
the global wedge G1. On the separate ~0.73M synthetic R0 task the composite
was .503 B0, .475 B1, .123 H1. Loss alone cannot certify recall. The
[100M/200M context study](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/arch7d-100m-200m-longctx-study/README.md)
likewise calls for separate language loss and passkey tests. R2 saw **fewer**
tokens than R1. These short runs neither establish convergence nor select
an architecture at 50M.

The frozen BPE-8192 experiment used Modular-AI general documents and BCIR
technical documents, split by document. Its special ID 8191 and byte fallback
are not the v2 contract. The 500 fact probes occur verbatim in training;
top-1 was zero on the arms above. Keep that as a memorization diagnostic.
Require a separate unseen test before making any generalization claim.

| Other evidence | Consequence for the next run |
|---|---|
| [#844](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/844) · [AMX branch report](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/blob/8872def6fe3984a3fbb419139ec9038b59f343e7/docs/research/BCIR_MIXER_EXT_AMX_PORT_2026-12-14.md), open at review | At ~34M, four threads, guard off: GQA 5,290 vs 3×GDN-2 + MLA 2,850 tok/s. Separate hardware and guard policy. The hybrid's 300-step mean CE change was +0.007; the 1,000-step GQA check is open. Do not transfer Haswell rankings to AMX. |
| [#843](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/843) · [MPA study](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-mpa-arithmetic-study/README.md) | Use the numerical reference to test one arithmetic change at a time; arithmetic tests alone do not establish LM quality. |
| [#841](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/841) · [G5 50M precision sweep](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-g5-precision-and-geometric-growth-study/results/stage4_50m_multiseed_precision_sweep.json) | 50.48M, 36 steps, 4,608 tokens per seed, three seeds: BF16 Kahan 3.5872 ± .0731 vs FP32 3.6338 ± .0332 BPB. Treat this as feasibility. Repeat at equal exposure and equal time separately before selecting precision. |
| [#840](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/840) · [audit-corrected v2](https://github.com/Mecca-Research/Modular-AI/blob/6c5218f19ad7989eeffaa4f4cfc5dcaab7c6e842/BCIR%20Model%20Training/bcir-17papers-600m-to-1b-study/results/stage2_600m_to_1b_training_accuracy.json) | Supersedes #839's original training comparison. At 600M, six steps × 128 tokens per seed, three seeds: paired M3−M2 +.07022 ± .09533 loss. No resolved winner or 1B quality result. |
| [#837](https://github.com/Mecca-Research/Binary-Correspondence-Intermediate-Representation/pull/837) · [600M systems study](../docs/research/BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md) | Include ingestion and checkpoint costs in the consumer run. Isolate the codec with identical numerical work before attributing speed to it. |

### Next training step after the UC-8b studies

The [H2 experiment plan](tools/slm/H2_NEXT.md) compares the #852/#243
six-arm results with the #853/#244 fixed-input study. Both found a
bits-per-byte improvement over shuffled inputs. Neither establishes
a reliable accuracy gain for the proposed hybrid. The fresh H2-A0
recall runs reproduced both four-layer controls. A 2:1 GDN-2 to
NoPE-MLA schedule saved state but returned one answer ID per seed.

**H2-A1 and H2-A2 are complete.** The [training report](tools/slm/H2_RESULTS.md)
records 24 depth and width fits, 24 paired transfer fits and the
separate controls. GQA at 4 × 128 retained 61.76% recall. The best
12-layer GQA mean was 29.60% under the original schedule. Staged
four-layer H1 reached 71.67% two-choice homoglyph accuracy, below
the 80% target. Keep the four-layer GQA reference. Test clipping and
warmup before another ratio sweep. The [staged follow-up](tools/slm/H2_STAGED.md)
crossed category loss and zeroing on 96 new characters. The
[December training review](tools/slm/SLM3_EVIDENCE.md) selects paired
MPK/GQA tests and separates real decode from cache timing. The
[paired study](tools/slm/SLM45_RESULTS.md) exercises these controls. Reuse
SLM-4 replay for fixed-weight retrieval comparisons. Leave the 50M and stable runtime
decisions open. Keep H2-B with deferred
kernel work. H2-C follows the individual legality, replay and verification
gates. H2-D needs SLM-12 and the SLM-13 decision before stable promotion.

### 7.2 Matched training ladder (proposed, not a CI training budget)

1. **Freeze the comparison before training.** Pin a redistributable fixture
   in CI and digests for the larger offline data. Partition by source document
   before windowing; remove duplicates across splits, exclude evaluation
   passages from retrieval and fit merges, providers and projection on train
   only. Freeze a development set for LR selection and a separate locked test.
   Record shard order, byte spans, UCD/profile, tokenizer, source/engine revisions,
   hardware, flags and optimizer. Missing archived shards mean a *new* baseline.
2. **SLM-1: isolate the interface.** Reproduce the frozen tokenizer control,
   then test pinned normalization alone, scalar alignment alone where legal,
   v2 with features disabled, true features, and shuffled features at equal
   width. Preserve original byte offsets through compositions and expansions.
   Log normalized bytes separately. Compare BPB on the same target bytes;
   if normalization is lossy, use a common normalized target and report
   raw reconstruction loss separately. Never compare token perplexities
   across tokenizers as though units were the same.
3. **SLM-2–7: isolate retrieval and routing.** Fix the checkpoint and replay
   no lookup, exact lookup, shuffled rows and verified lookup. Then train
   router off/on and a capacity-matched control. Hold inputs causal: no
   token feature, query or retrieved target may see the answer. Require
   exact row/rank parity, certificate replay, invalid-candidate rejection
   and a mismatched-generation negative. Price selection, lookup, verifier
   and decode together. A null or shuffled control matching the gain stops
   attribution to Unicode knowledge.
4. **SLM-12: screen before scaling.** Start with R0 recall, then ~4.8M and
   ~11.5M matched H1/B1/B0; advance two finalists to ~50M only after a
   memory and resume test. Use at least seeds 101/202/303 paired across arms,
   the same LR search allowance, equal source windows and context, matched
   active parameters (publish total and active), optimizer and precision.
   Run matched-token comparisons with a fixed tokenizer; for changed
   tokenizers match source bytes. Report a separate equal-wall budget.
   Publish per-seed outcomes, paired differences and uncertainty. Repeat with
   more seeds if intervals cross the declared margin; never select on test.
5. **SLM-13: decide per workload.** Predeclare the primary endpoint, minimum
   worthwhile gain, recall/technical-loss non-inferiority margins, peak memory
   and latency ceilings. Require a paired interval supporting that gain and
   every guardrail, finite gradients, exact resume under the declared arithmetic
   contract, held-out scripts, passkey-by-distance and real prefill plus
   stateful B=1 decode. Report general/technical BPB, tokens and bytes/s,
   state and peak RSS, first-token and steady-state p50/p95/p99, and cost
   per accepted answer. Unresolved or regressed results keep the control.
   Only then try MoE, reduced optimizer state or a precision change separately;
   the archived H1 MoE changed total capacity as well as routing.

### 7.3 Property and external evidence

Two kinds of evaluation, kept apart because they answer different questions.

**Property gates** (this repository's kind): every mechanism has a gate that can
fail. The lookup returns exactly the rows the predicate admits and ranks them by
exact integer distance; the tree mask admits exactly the dependency paths; the
recursive cell's gradient matches its closed form; the record stream round-trips
byte-exact; the tokenizer's digest ties to the tables' generation. These are
listed per slice in §6 and proved RED in each slice's PR.

**Benchmarks** (the proposal's kind): MMLU and ARC-Challenge, GSM8K and MATH,
CoLA, plus the proposal's three linguistic measures — analogy and etymological
cross-transfer, neologism decomposition into Unicode-anchored roots and affixes,
and a register-modulation score. All are *external* datasets: they are admitted
the way `run_real_model_gate.py` admits TinyLlama — pinned revision, SHA-256,
license reviewed, cache/build product never committed — and run by a harness
that emits a timestamp-free report with the dataset digest, the model
generation, the tokenizer digest and the Unicode generation. A number without
those four digests is not a result. The proposal's linguistic measures need
judged sets that do not exist yet; they are built the way `eval-set-v1.json`
was built for retrieval (derived from structure the repository already has —
here the lexical-graph tables — and gated on properties, not on a score), and the
register score is defined against the stratum labels of the lexical graph
(Germanic / Norman-French / Renaissance Latin-Greek) rather than by a judge model.

No benchmark result is a gate. A benchmark that regresses between two model
generations is a finding recorded in the ledger; a gate that fails blocks the
slice. The distinction keeps a learned score from ever becoming a verdict.

## 8. Placement on the L0–L3 ladder, and what is exact

The two-truth quarantine (`docs/BCIR_LANGREF.md` §14; `bcir/tests/test_hot_cold.py`)
governs BCIR's own plan execution: no learned inference on L0, decisions
compiled out. The SLM is not on that path — it is a hosted model, opt-in, in
the import-quarantined laboratory — but its components still have to be placed,
because the same three questions (learned or exact? frozen or live? who
actuates?) decide what a gate can promise.

| Component | Placement | What is exact | What is learned, and where frozen |
|---|---|---|---|
| Relational selection (predicates over the character and lexeme tables) | data, exact | row sets, counts, joint statistics, sort keys, skeletons, IDNA status | nothing |
| Vector ranking (Q15 top-k under the mask) | L1 — frozen tables | the ranking over the given codes (integer arithmetic, declared tie-break) | the embeddings: produced by a provider, quantized to Q15 with the repository's rounding rule, published as a set with four digests, never recomputed at inference |
| Plan choice (which backend, which materialization) | plan time, priced | legality (four structural rules + the new ones of §2.7) | the cost constants (modeled, indicative, never gating) |
| The model's forward pass | hosted laboratory | shapes, dtypes, the mask's admitted set | the weights |
| Test-time search (`bounded_reasoning_search`) | L2 — bounded, replayable | the `verify` callbacks (engines) | the `propose` callback (the model) |
| Curriculum and evaluation | L3 — human-actuated | the ledger, the digests | which generation is promoted |

A learned quantity crosses into an exact one at exactly one kind of place: a
frozen, digest-recorded table (the Q15 set, the tokenizer JSON, a generation).
Nothing learned decides legality, nothing learned is recomputed inside a lookup,
and nothing in the lookup path imports `torch`.

## 9. Risk register, and what this roadmap refuses to claim

- **Scale.** Hosted lab limits (including the adaptive model's 50M-element
  ceiling) are local safeguards. They are not native CPU training limits.
  A short large-model run establishes execution, not quality or a deployment
  budget. Keep full-size experiments outside ordinary CI with host-specific
  receipts; a GPU is neither assumed nor a substitute for a capability test.
- **External data.** Dependency trees, lemmatized corpora, register-stratified
  literature, etymological graphs, benchmark sets: all external, all under
  their own licenses, all admitted only as pinned cache/build products with the
  audit's license review, none committed. The proposal's Tier 1–4 lexical
  graph (PIE roots, sound laws, strata) has no open dataset this roadmap can
  name today; §4.4 defines the tables it would fill and the gates over them,
  and the slice that fills them starts with a GO/STOP decision on a source.
- **Stroke vectors.** The UCD has radical and stroke *counts*, not stroke
  *sequences* (UNICODE_ROADMAP §7.4). "Sub-character stroke vectors" means, in
  this roadmap, vectors over UCD-derived structure until an external IDS source
  passes its GO/STOP gate.
- **The stable model does not change.** Tree masks and recursive cells live in
  the adaptive laboratory; `DecoderSpec`, BCIRQ8 and the standalone C decoder
  are untouched by every slice below. Promotion into the stable path is a later
  decision with its own gate, taken only after the laboratory model has a
  measured advantage on the property gates *and* the benchmarks with provenance.
- **Two-truth.** No learned organ enters BCIR's plan execution; the SLM's lookup
  engine is `training/tools` plus the C kernels, and `training/` is never a
  build dependency of BCIR.
- **No paper result is restated as BCIR-measured performance.** The proposal's
  citations are context, not evidence.
- **Everything BCIR emits is TMSAO-4.** The planner's chosen plan is the
  cheapest *legal* plan under a modeled price, not an optimum.

## 10. Dependencies, ownership, and where the gates run

| Slice | Needs from the Unicode roadmap | Rail it lands on | CI job that owns its gate |
|---|---|---|---|
| SLM-1 | UC-7 (repository NFC, `byte_bpe.v2`), UC-8 (`records.der`, UAX #29) | `bcir/kbcir`, `bcir/hosted/training` | `hosted-model` (`--require-torch` for the hosted twin); the quick tier for the contract |
| SLM-2, SLM-3, SLM-4, SLM-5 | UC-3 (character generation), UC-5/6 (engine columns), UC-8 (record); synthetic two-space tests now, real providers at UC-10 | `training/tools`, `bcir/asn1` (envelope), `bcir/tests` (witnesses) | `training-llvm` (`verify_unicode.py`), `host-portability` (`--require-native`) |
| SLM-6 | UC-5, UC-6 | `bcir/hosted/training` (`reasoning.py` callbacks) | `hosted-model` |
| SLM-7, SLM-8, SLM-9, SLM-11 | UC-8 for SLM-7b | `bcir/kbcir`, `bcir/hosted/training` | `hosted-model` |
| SLM-10 | — (its own GO/STOP) | `training/tools`, `training/<lexicon>` | `training-llvm` |
| SLM-12, SLM-13 | — | `tools/models` | `hosted-model`; the GO/STOP doc under `docs/` |

The two roadmaps share one CI discipline: a new verifier joins the job that
runs its siblings; a `--require-X` flag is passed exactly where the job
installed X; every skip is named. UC-1a is a block catalog only.
No SLM slice starts before UC-3; the scheduled sequence begins after UC-8.
