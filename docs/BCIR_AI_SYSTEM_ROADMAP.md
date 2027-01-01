# BCIR AI system: one knowledge plane, its planner, and its processes

> **Status: design (2026-11-08); no AIS slice has landed.** This roadmap defines how the hybrid
> database ([`training/DATABASE_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/DATABASE_ROADMAP.md)), the Unicode 17.0
> database ([`training/UNICODE_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/UNICODE_ROADMAP.md)) and the
> small-language-model laboratory ([`training/SLM_ROADMAP.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/SLM_ROADMAP.md)) work
> as one system rather than three. It covers what K_BCIR and GEM+ do in that system, which
> algorithms it needs beyond those roadmaps and the ML program, and how the system becomes a set of
> operating-system processes on the kernel's IPC. The processes serve three workloads: building and
> querying the learning database, language processing, and automated metaprogramming (agent
> coding).
>
> It is a companion roadmap in the repository's authority order. It changes no law (R1–R25), no
> frozen ABI and no landed slice; every mechanism it names is either landed (with the slice that
> landed it) or labeled proposed. [Master §3.1](BCIR_MASTER_ROADMAP.md)
> pairs AIS-1 through AIS-5 with Malayalam through Tibetan after the
> offline database and model lookup gates. Later slices retain their driver prerequisites.

## 1. The answer in brief

- **One system means five shared things:**
  - one identity, a knowledge epoch that binds every generation a result read;
  - one planner, K_BCIR's legality before cost on the 12-axis `CostVector`;
  - one artifact path: module → K_BCIR plan → GEM+ schedule → StreamPack → executor;
  - one certificate family, DER envelopes and TMSAO certificates;
  - one data plane, immutable generations read as borrowed views.

  The three programs each already use most of these. What is missing is the epoch, and query and
  text processing taking the same artifact path the training step already takes (PX-2b).
- **K_BCIR and GEM+ need no new laws and no new cost axes.** They need:
  - new claim families: query operators, text operators, channel placement;
  - the landed region kinds put to new use: SDF and timed regions (G23/G24) for the
    producer–consumer pipeline between services, and expected cost (G22) for a lookup cache;
  - the `fabric` and `sync` axes populated, which the lookup's price leaves at zero today;
  - the knowledge epoch declared in the scope identity's existing generations component (G0's
    `G`), so no new component and no scope version.
- **Six algorithms are needed beyond the Unicode roadmap and the ML system** (§4.3, AL1–AL6):
  - equi-joins over the catalog's sorted columns and postings;
  - batched multi-query lookup with shared scans;
  - a fused, streaming native text pipeline (UTF-8 → NFC → segmentation → BPE);
  - lookup caching priced by expected cost;
  - channel-mode selection between the three IPC modes;
  - an append-only stream generation for data produced while training runs.

  Approximate nearest neighbours stay a measured decision at UC-10's scale, not a default.
- **The OS model is eight service roles on the IPC program's four primitives** (§5).
  Control travels as control records (G14) on SPSC rings (G15). The six v1 kinds already move
  an epoch and lease a buffer; request and completion kinds are appended in a v2. A record
  carries digests, offsets and capabilities, never payloads. Data travels as immutable
  generation files mapped read-only, and as batch buffers whose ownership moves. Each role is a JIT-microkernel catalog entry: a
  preverified service bundle (driver roadmap §7.5).
- **It is buildable before native kernel work.** Rung I1 (one process, in-process
  RuntimeChannel) and rung I2 (separate Linux processes, shared regions, futex and eventfd
  semantics) need no driver. Native IPC (I4/I5) follows the driver ladder as already planned,
  and so do the device data paths: NVMe for generations, DMA leases for zero-copy batches,
  timers for deadlines.

## 2. What already exists, and where the seams are

| Piece | Landed | Where |
|---|---|---|
| A legality-first query planner priced on K_BCIR's `CostVector` | S1–S19 | `training/tools/plan.py`, `training/tools/db/` |
| Content-addressed generations, one transaction per publish, a `CURRENT` pointer | S6, S13 | `training/tools/generations.py`, `catalog.py` |
| The Q15 top-k under a predicate mask; Q8 matvec and row dots | native AI ABI v1 | `runtime/c/bcir_ai_kernels.c` |
| The lookup's legality rules, price, DER certificate and L0–L3 placement | hosted lookup through SLM-5 implemented, service integration open | SLM_ROADMAP §2.7–§2.11 (SLM-2–SLM-5) |
| The Unicode generation: pinned UCD, records, the one UAX #15 implementation | UC-1a through UC-3b provide block lookup and a profile-bound generation of 2,285 ordered Latin-stage characters. The full digest binds the source pins even for identical rows. UC-4 normalizes and folds from pinned tables. UC-5 binds collation to a nine-manifest generation. UC-6a adds confusable classes and identifier checks in a ten-manifest generation. UC-6b adds nontransitional IDNA and Punycode with an eleventh manifest. UC-7 binds corpus and tokenizer v2 and lexical revision 2 to this generation. UC-8a adds canonical DER and catalog parity. UC-8b provides grapheme and word boundaries. SLM-1 is next. | UNICODE_ROADMAP §5, §10 |
| The native training step as a K_BCIR-planned, GEM-hydrated StreamPack program, run from data, its memory placed by lifetime | NDT-GEM, PX-1 to PX-5 | `research/BCIR_GEMPLUS_ROADMAP.md` §9 |
| Control records, the live SPSC ring, the data-plane hand-off of borrowed views | G14, G15, G16 | [`kernel/BCIR_CONTROL_PLANE_ABI.md`](kernel/BCIR_CONTROL_PLANE_ABI.md), [`kernel/BCIR_LIVE_RING_ABI.md`](kernel/BCIR_LIVE_RING_ABI.md) |
| Exact solvers and lower bounds (TMSAO-1/2), joint schedule × memory, expected cost, SDF and timed regions, I/O bounds, value-priced optimization depth, signed plans | G4, G28, G22, G23/G24, G25/G26, G27, G21 | `bcir/kbcir/`, `bcir/gem/` |
| Bounded reasoning search with pluggable `verify`; the append-only training-pipeline ledger | landed | `bcir/hosted/training/` |
| Bounded subprocess execution and the subject-neutral grading rail | landed | `training/tools/safe_process.py`, `grading.py` |
| Context shards and dual optimization memory | contract and bounded oracle | ML roadmap §1.4.1; [`kernel/BCIR_HAM_MEMORY_FABRIC.md`](kernel/BCIR_HAM_MEMORY_FABRIC.md) |
| Intent → claim-graph synthesis under law | design | ML roadmap §8.6 |
| The IPC program: four primitives, the channel tuple, rungs I1–I8 | planned | driver roadmap §7.4 |

**The three seams this roadmap closes:**
1. **The query planner is a second planner.** `plan.py` prices on `CostVector` but plans outside
   the K_BCIR → GEM+ → StreamPack path the training step now takes. Its plans therefore carry no
   TMSAO certificate above TMSAO-4, and they cannot be scheduled together with the step that
   consumes them.
2. **Generations bind pairwise, not as one.** SLM-2's `generation` rule checks that a plan's
   catalog, sets, projection and engines agree. No single record names everything a result read:
   the Unicode version, the catalog, the sets, the tokenizer, the checkpoint and the plan baseline.
3. **The engines are corpus-side.** The database and the Unicode rail live under
   `training/tools/`, and the IR may not import them (`AGENTS.md`, the one-way corpus law). A
   service the OS runs is IR-side, so each engine the services need gains an IR-side twin. It
   lives in `bcir/` with a `runtime/c` form where the hot path needs it, and is proven equal by
   a parity gate that lives corpus-side: `training/tools` may import `bcir`, never the reverse.
   UC-4 implements normalization in this direction (`bcir/hosted/training/unicode_normalize.py`).
   The corpus data crosses as data.

## 3. The unified system

### 3.1 One identity: the knowledge epoch (AIS-1)

The [installed ASN.1 module](../bcir/asn1/BCIR-Knowledge.asn1) defines a
bounded `KnowledgeEpochV1` and a detached `EpochCertificateV1`. The
[scope binding](../bcir/kbcir/knowledge.py) and the [hosted lookup](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#knowledge-epochs)
share this record. The source registry generation includes policy. A
second digest binds the selected revisions. The request-specific grant
is bound separately to the evidence so access by one user never grants
access to another. A historical proof permits verification only.

The [source registry](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/TRAINING_LANGREF.md#source-registry)
supplies an offline input to this design. [Offline RAG](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/SLM67_RESULTS.md)
now checks captured revisions, byte spans and fresh authority on replay.
The [UC-9 Greek replay](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_RESULTS.md) extends this
to natural passages and ambiguous queries. [UC-9 Cyrillic](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_CYRILLIC.md)
checks mixed-script lookalikes in identifiers, queries and evidence.
[Armenian and Georgian](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_ARMENIAN_GEORGIAN.md)
repeat the comparison with two more catalogs. [Hebrew and Arabic](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_HEBREW_ARABIC.md)
add logical RTL citations and display checks. [Syriac](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_SYRIAC.md)
adds word-final Alaph and an eighth binding. [Thaana](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_THAANA.md)
tests logical UTF-8 ranges and access denials across nine bindings.
[NKo](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_NKO.md) checks RTL digits and tone order
across ten bindings. [Devanagari](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_DEVANAGARI.md)
checks conjuncts and logical source bytes across eleven bindings.
[Bengali](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_BENGALI.md) checks two-part vowel signs,
conjuncts and cited spans across twelve bindings. [Gurmukhi](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_GURMUKHI.md)
tests virama, addak and Punjabi notice updates across thirteen bindings.
[Gujarati](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_GUJARATI.md) tests mark order, conjuncts
and Gujarati notice updates across fourteen bindings. [Odia](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_ODIA.md)
tests vowel composition, nukta and citations across fifteen bindings.
[Tamil](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TAMIL.md)
tests split vowels, pulli and original source spans across sixteen bindings.
[Telugu](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TELUGU.md)
tests split AI, conjuncts and source ranges across seventeen bindings.
[Kannada](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_KANNADA.md) checks recursive OO,
virama and original byte ranges across eighteen profiles.
[Malayalam](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_MALAYALAM.md) repeats the comparison
on nineteen profiles and binds two source revisions per profile as well
as nine training runs.

The epoch pins Unicode, catalog generations, fingerprints and ID order,
embedding definitions and codes, tokenizer, optional projection and
checkpoint, the plan baseline and any registry and revision pair.
The SHA-256 identity covers canonical DER. It excludes elapsed times.
The detached representation preserves the original evidence bytes.

- **One epoch per certificate.** Selection, lookup, plan, TMSAO, training
  stage, checkpoint, inference and action share the same certificate
  shape. Verify the kind, scope, epoch, exact payload and any admission
  against trusted inputs. The binding is an integrity check. A signed
  artifact still needs its own signature verification.
- **One epoch per plan.** Reject mixed reads before pricing. Only an
  explicit migration may name both the old and destination epochs.
- **Publish at quiescence.** The in-process publisher checks the prior
  epoch and refuses activation while any reader holds a lease. Protected
  delivery separately rechecks the live grant, revision and citation.
  Interprocess publication and buffer leases belong to AIS-6 and AIS-7.
- **Scope stability.** `ExecutionScopeV1.G.knowledgeEpoch` carries the
  digest. Rebinding the same record is idempotent. Changing only the
  epoch moves only G. The version and other components stay fixed.

Use `knowledge_epoch=` on the exact schedule and selection solvers,
`scope_for`, the measured-plan producer and dispatch and the three
GEM certificate builders. A saved search frontier belongs to that
epoch. Timing lookup and hardware attestation counts use a key over the
workload and epoch. The scope still declares the workload in W and the
epoch in G. A missing measurement falls back to the heuristic. A plan
statement must name the resulting scope and its program. Its signature
and trust window are checked independently by G21.

### 3.2 One planner, one artifact path

Every operation the system performs is a BCIR module planned by K_BCIR and hydrated by GEM+.
Training already is (NDT-GEM, PX-2b). The table names the claim family for each workload:

| Workload | Claim family | Status |
|---|---|---|
| A training step | kernel calls, launches, arena spans | landed (PX-2b) |
| A lookup | `resolve` (predicate → selection), `intersect` (postings), `seek` (sorted index), `topk` (Q15 kernel, masked), `fuse` (shards, two spaces), `fetch` (late materialization) | [implemented for hosted Q15](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#query-programs) (AIS-2) |
| A text batch | `decode` (UTF-8, bounded), `nfc` (quick-check then full), `segment` (UAX #29), `bpe` (byte_bpe.v2), `features` (character records) | [AIS-5](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TIBETAN.md) native text and hosted feature alignment |
| An inference request | lookup, prompt assembly, decoder steps (L0) | proposed (AIS-6) |
| An agent action | retrieve, propose, build, verify, record | proposed (AIS-8) |

The pipeline is the same for each workload:
1. The R-laws and the appended structural rules refuse first.
2. K_BCIR prices the legal candidates.
3. GEM+ schedules the chosen plan.
4. The result hydrates into a StreamPack.
5. The Python oracle and the C twin execute it, their outputs compared.

`plan.py` stays the corpus-side oracle for lookups; the IR-side query module matches it plan for
plan and row for row (the parity gate, §2 seam 3). What this buys:
- one schedule for a training step together with the lookups it consumes (G23's SDF rates);
- TMSAO-1/2 certificates on small query plans from the exact solvers (G4, G28);
- signed plans (G21) for every service request.

The [AIS-2 study](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_SINHALA.md) compares 6,720
candidates and 984 decisions, then replays 2,560 Sinhala requests over
twenty profiles. Each program uses the existing dispatch opcode. Exact
selection and placement certificates apply to the dispatch graph.
The service signature and co-scheduling goals above remain separate.

The [AIS-3 study](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_THAI.md) groups compatible
Q15 scans for 2,688 Thai requests under 42 serving epochs. It retains
each solo receipt and records the shared packed bytes separately. G22
prices handle reuse from observed replay counts. Live admission and
independent delivery checks remain mandatory on hits.

The [AIS-4 study](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_LAO.md) joins catalog
indexes and restricts reader inputs using the subject and relation
of each ranked fact. Its [next experiments](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_LAO.md#next-experiments)
separate syntax supervision, compressed retrieval and review of generated
records so each change has an independent baseline.

The [AIS-5 study](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TIBETAN.md) decodes borrowed
UTF-8 chunks in C. The result distinguishes original from normalized
offsets. The caller can retain the original chunks for citations and
use the existing SLM-1 records for features. The tokenizer may merge
across word or chunk boundaries. For retrieval, the Tibetan controls
also check that a shared lexical vector can reuse a ranking while the
two questions require different decisions.

### 3.3 One certificate family

Certificates are DER out, BER in. Each records its legal and refused candidates and the chosen
one, separated from cost:

| Certificate | Where it comes from | Status |
|---|---|---|
| The `SelectionEnvelope` | the ASN.1 rail (`bcir/asn1/manifest.py`) | landed |
| The `LookupEnvelope` | [SLM-4](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#replay) | hosted replay and optional epoch receipt implemented |
| The plan statement | `PlanStatementV1`, G21 | landed |
| The TMSAO certificate | G4 onward | landed |
| The training ledger's stage records | `TrainingPipelineLedger` | landed |
| The knowledge epoch | [AIS-1](../bcir/asn1/knowledge_epoch.py) | implemented for hosted execution with detached certificates |

A measured sidecar stays outside the digest and labeled measured. This is what full traceability
means operationally: any number the system reports carries the epoch, the plan and the
certificate that produced it, and replays byte-identically on another host (SLM-12's rule, made
system-wide).

### 3.4 One data plane

Generations are immutable, so they are the zero-copy unit:
- **Shared, not copied.** Columns, postings, sorted indexes, Q15 codes, character records and
  checkpoints are written once and read through mapped, read-only views. G16 hands borrowed
  views across the control plane. Readers share one mapping and take no locks.
- **Swapped, not edited.** A new epoch is published (S13), readers move at a quiescent
  boundary, and the old epoch is retired when its last reader leaves.
- **Ownership moves, bytes do not.** Batch buffers between services move by transfer of
  ownership, the lease of driver roadmap §5.5, never by copying.

## 4. K_BCIR and GEM+ in the system: what changes, and the new algorithms

### 4.1 What stays

The law and the price stay as they are:
- the R-laws and legality before cost;
- the 12 axes: `compute`, `memory`, `compile`, `accuracy`, `verification`, `fabric`, `sync`,
  `reliability`, `security`, `thermal`, `power`, `contention`;
- the TMSAO ladder;
- the two-truth quarantine (learned proposers rank and propose; they never certify);
- the L0–L3 placement ladder.

### 4.2 What K_BCIR and GEM+ gain (no new laws)

- **New claim families** (§3.2's table): query operators, text operators and channel placement.
  Each is a registry entry with its legality and its price; none is a new R-law.
- **Populated axes.** The lookup's price leaves `fabric`, `sync`, `reliability` and `security`
  at zero today, and rightly: one process, no boundary. Across processes they become real:
  - `fabric` is the bytes crossing a protection or device boundary;
  - `sync` is the wakeups, barriers and doorbells: the `T_sync + T_wake` terms of the driver
    roadmap's `T_IPC`;
  - `security` is the capability checks a channel mode keeps;
  - `reliability` is a restart's recovery work.
- **Region kinds put to work.**
  - G23's SDF region with its FIFO bounds models the text → store → train pipeline: its balance
    equations fix batch sizes, and its FIFO bounds fix ring sizes.
  - G24's max-plus cycle time is the pipeline's throughput floor, so a ring or batch choice
    carries a certificate.
  - G22's expectation semiring prices a cache from a measured `BranchProfile`.
  - G25/G26's I/O bounds price a scan against its compulsory loads.
- **Scope identity.** The knowledge epoch is declared in `ExecutionScopeV1`'s existing `G`
  component (§3.1).

### 4.3 The algorithms this system needs

None of these is in the Unicode roadmap or in the ML system as built:

| Id | Algorithm | Why it is needed | Exactness | Slice |
|---|---|---|---|---|
| AL1 | **Equi-joins over the catalog**: merge join over `order.bin`'s sorted columns, hash or postings join over indexed columns. Where the key is an indexed column, the join's size is computed exactly from the two sides' value counts, Σ_v count_L(v) · count_R(v), as S15 computes conjunctions exactly | UC-3 makes a second table; SLM-10's lexical graph is three tables (characters, lexemes, edges) whose traversals are joins | exact; legality refuses a join whose key types differ or whose generation differs | AIS-4 |
| AL2 | **Batched multi-query lookup**: one masked kernel pass over the union of a batch's selections, a per-query top-k and an exact split of the shared scan's cost | a training step issues one lookup per sequence; B separate scans re-read the same codes B times | exact: each query's result equals its solo result, which the parity gate checks | AIS-3 |
| AL3 | **A fused streaming text pipeline in C**: UTF-8 validation, NFC quick-check falling back to full composition, UAX #29 boundaries and byte_bpe.v2 merges in one pass over a borrowed input, no intermediate strings, tables generated from the Unicode generation | the native data plane has "no string or code-point primitive" (SLM_ROADMAP §1.3); tokenization in Python bounds every text-heavy workload | exact: byte-identical to UC-4, UC-8 and SLM-1's oracles on their conformance suites | AIS-5 |
| AL4 | **Lookup caching priced by expected cost**: a result cache keyed by (epoch, request digest), admission decided by G22's expectation over a measured `BranchProfile` | retrieval-augmented training repeats queries on every pass over its data; agents repeat retrievals within a task | the cache is exact (content-addressed); its admission rule is priced, not learned | AIS-3 |
| AL5 | **Channel-mode selection**: same-domain call, shared region or protected message channel, chosen per channel by K_BCIR (driver roadmap §7.4's three x86 modes) | the IPC program names the choice; this states it as a claim with legality and price | legality is structural; the price is modeled until measured | AIS-7 |
| AL6 | **Stream generations**: an append-only generation for data produced while training or agents run (agent transcripts, accepted patches, new judged queries), sealed into a normal generation at a boundary | continual learning and agent coding produce data mid-run; today every generation is a whole publish | exact; a stream is never read as sealed | AIS-9 |

Two decisions are measured rather than assumed:
- **Approximate nearest neighbours** reopen only when UC-10's row count arrives
  (DATABASE_ROADMAP's reopening condition, ~50,000 rows). Even then they enter as a
  non-`EXACTNESS` backend the `exactness` rule already fences.
- **Learned proposers** stay at L2: the reasoning proposer, the code proposer and the routing
  gate. Each is promoted only past a written gate of the kind
  [`training/LEARNED_EMBEDDING_GATE.md`](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/LEARNED_EMBEDDING_GATE.md) holds.

## 5. The OS processes, on the kernel's IPC

### 5.1 Eight service roles

Each role is a JIT-microkernel catalog entry, a preverified service bundle (driver roadmap §7.5).
Its manifest carries:
- its code identity, its epoch reads, its channels and its capability routes;
- its resource budget, including cores, huge-page arenas and the NUMA node;
- its rollback generation.

Heavy optimization happens offline. A role starts from an immutable image and binds only
declared configuration.

| Role | Does | Owns | Reads | Hot path |
|---|---|---|---|---|
| **text** | Unicode validation, normalization, segmentation, tokenization, character features | nothing mutable; one Unicode generation pinned | UTF-8 batches | AL3 (C) |
| **store** | catalog queries, lookups, joins, publishes | the single writer of each catalog (S13); many readers | generations (mapped read-only) | the Q15 and Q8 kernels, AL1, AL2 |
| **train** | the native decoder trainer and the hosted stages | the training arenas (NDT-PAGES, NDT-MEM), the checkpoint stream | batches from text and store; lookups from store | the NDT kernels (C) |
| **infer** | BCIRQ8 inference (L0), prompt assembly | the KV cache | checkpoints; lookups from store (L1) | `bcir_llama` (C) |
| **plan** | K_BCIR and GEM+ planning, certificates | the plan cache | epochs; the workload component `W` | offline; online only within G12's work-unit budgets and G27's value |
| **verify** | the R-law verifier (`bcir-opt -bcir-verify`), the C front (`bcir-cc`), tests in a bounded sandbox (`safe_process`'s bounds as a service) | nothing mutable | modules, sources | the verifier rails |
| **ledger** | provenance and telemetry: envelopes, certificates, epochs, the data-DNA loop | the append-only ledger | everything's records | append-only writes |
| **agent** | metaprogramming orchestration: intent → retrieve → propose → build → verify → record | an agent's stream generation (AL6) | store, infer, verify | `bounded_reasoning_search` |

A ninth role, **sentinel**, is proposed (2026-12-23) beside ledger and verify. It learns each
machine's normal telemetry, wakes on drift, snapshots and replays what it saw, and proposes tests
and corrections that a policy decides. It owns its baselines and a frozen model, and its hot path is
a C gate only. It starts after AIS-7 and runs off the x86 part where the stack allows
([`kernel/BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md`](kernel/BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md) §4).

### 5.2 How the roles talk: the four primitives

Every channel is the IPC program's tuple `(id, generation, producer, consumer, region, ring,
event, rights, ordering, failure policy)`, admitted once:
- **Control** is the control record (G14) on per-pair SPSC rings (G15). A record carries a
  kind, sequence, generation, capability and integrity metadata, never a payload.
  - **v1's six kinds already run the system's lifecycle.** `lease` grants a buffer. `quiesce`,
    `generation` and `activate` move a service to a new epoch at a boundary, with `activate`
    naming the epoch's digest as its artifact (proposed). `rollback` restores the previous
    epoch, and `cancel` withdraws earlier requests.
  - **Requests and completions are new kinds**: a lookup, a text batch, a build. They are
    appended in a v2 of the record, as the frozen-ABI rule requires, fixed-size like v1's, and
    carry content digests, region offsets and a lease id (proposed, AIS-6).
  - **Which rule a record or a shard has** where it is an ASN.1 type is in the placement record
    ([`research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md`](research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md)):
    COER for a fixed record on a ring, UPER for a shard of tokens that is stored or sent, DER for what is
    signed, and the native layout where a loop reads words in place.
- **Bulk data** sits in **shared regions**:
  - generations mapped read-only into every reader;
  - batch and result buffers leased with a transfer-of-ownership record.
- **Wake-ups** are **doorbells** past a threshold, and **waitable words** (futex semantics) when
  a ring is empty or full.
- **Batched requests** use **SQ/CQ rings** with registered buffers: lookups from train, builds
  from agent.

The steady state of a lookup from the trainer:
1. train writes a v2 request record (the epoch digest, the request digest, a leased query
   buffer) to its store ring and rings the doorbell past the batch threshold.
2. store resolves the batch with AL2 and writes the top-k row ids into the leased result buffer.
3. store returns ownership with a completion record carrying the `LookupEnvelope` digest.
4. ledger receives the envelope.

No byte of a generation is copied, and nothing is serialized beyond the record.

### 5.3 The workloads as process graphs

- **Building the learning database.**
  1. text normalizes, segments and tokenizes the sources.
  2. store builds chunk and character tables, then sets.
  3. store publishes an epoch.
  4. plan re-records the plan baseline.
  5. ledger seals the epoch.

  Throughput is G24's cycle time over the text → store pipeline.
- **Querying it for deep learning.**
  - train ↔ store lookups (AL2, AL4) inside the training step's schedule;
  - checkpoints stream to store as generations;
  - one epoch per run unless a migration is declared.
- **Language processing.** text → infer, with infer ↔ store lookups at L1. The L0 decoder stays
  lookup-free (SLM_ROADMAP §2.11).
- **Automated metaprogramming (agent coding).**
  1. agent takes an intent and retrieves from store.
  2. infer proposes a candidate: a patch, or a claim graph under ML roadmap §8.6.
  3. verify builds it and checks it: the R-laws, `bcir-cc`, the tests, in the bounded sandbox.
  4. `bounded_reasoning_search` accepts or rejects. This is SLM-6 generalized: the engines are
     the `verify` callbacks, and a candidate that fails the law does not exist.
  5. agent records the accepted candidate to its stream generation (AL6), and ledger binds it to
     the epoch.

  The repository's own corpus, verifiers and grading rail are this workload's first data, and
  the one-way corpus law holds: the corpus is read as data.

### 5.4 Scheduling and memory policy for AI processes

The OS policy is itself a K_BCIR choice, priced on `contention`, `memory` and `fabric`:
- cores partitioned by role (the trainer's pool kept off store's and text's cores);
- huge-page arenas (NDT-PAGES);
- NUMA placement of each generation's mapping near its heaviest reader;
- ring sizes and batch sizes from G23/G24;
- wake thresholds from the measured `T_IPC` terms.

On Linux these use stock mechanisms first: affinity, cgroups, `madvise`, memfd, futex and
eventfd. They are measured against the comparators of the IPC rungs. The native microkernel
inherits the same manifests (driver roadmap §7.5) once I5 and the driver evidence exist. This is
the boundary the master roadmap's §3.2 draws: in-process memory pressure is the trainer's own
work; placement, pinning, wake-ups and cross-process copies are this layer's.

## 6. The slices

One gateable slice per PR, slice id in the title, RED before GREEN, a fault entry per new check,
exact gate output in the PR body. A slice that adds an IR-side twin of a corpus-side engine lands
its parity gate corpus-side.

| Slice | What | Depends on | Gate |
|---|---|---|---|
| **AIS-0** | this design | — | docs governance |
| **AIS-1** | the knowledge epoch: the record, its binding in every certificate, its declaration in `ExecutionScopeV1`'s `G` component | SLM-4, UC-8 | an epoch-mixed plan is refused; every certificate kind names one epoch; the scope digest moves when the epoch does and only then |
| **AIS-2** | [hosted lookup implemented](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#query-programs) as a StreamPack program with the query claim family, K_BCIR planning, GEM+ hydration, the oracle and the C twin | SLM-5, AIS-1 | parity with `plan.py` plan for plan and row for row over the plan baseline's requests; TMSAO-1/2 on the small plans the exact solvers reach |
| **AIS-3** | [implemented](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#batched-lookup) batched multi-query lookup (AL2) and the expected-cost cache (AL4) | AIS-2 | each query's result equals its solo result; the cache never serves another epoch; the admission price reproduces from the recorded profile |
| **AIS-4** | [implemented catalog equi-joins](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/unicode/LOOKUP.md#catalog-joins) (AL1) | AIS-2, UC-3 | join results equal the nested-loop reference; the computed size equals the joined row count on every indexed key; mistyped and cross-generation joins are refused |
| **AIS-5** | [fused native text pipeline](https://github.com/Mecca-Research/Modular-AI/blob/main/coding/tools/slm/UC9_TIBETAN.md) (AL3, complete) | UC-8, SLM-1 | byte-identical to the oracles on `NormalizationTest`, `GraphemeBreakTest` and `WordBreakTest`, and to SLM-1's tokenizer over the corpus; fuzzed under ASan and UBSan at the trust boundary |
| **AIS-6** | services at rung I1: text, store, train, infer and ledger in one process over RuntimeChannel; the control record's v2 request and completion kinds, on both rails; the pipeline priced as G23/G24 regions | AIS-2, AIS-5 | results identical to the direct calls; every v1 record still decodes byte-identically and every malformed v2 record is refused on both rails; the cycle-time certificate reproduces |
| **AIS-7** | services at rung I2: separate processes, read-only generation mappings, leased buffers, channel-mode selection (AL5) | AIS-6; DMA's lease laws (driver order 2) | rung I2's comparator (memfd + futex2 + eventfd); zero copies of generation bytes, counted; peer-death and stale-generation semantics |
| **AIS-8** | the agent loop: verify as a service, `bounded_reasoning_search` over code proposals, the sandbox's bounds | AIS-6, SLM-6 | a candidate failing any verify engine is never accepted, even when a witness gives it the best score; every accepted action names its epoch and certificate |
| **AIS-9** | stream generations (AL6); I3 asynchronous channels; the roles as JIT-microkernel catalog entries | AIS-7, AIS-8 | a stream is never read as sealed; the I3 comparator (io_uring); each bundle instantiates only from its signed manifest |

Native rungs I4 and I5, NVMe-backed generations (HMF-D4) and device transfers (HMF-D1/D2) follow
the driver ladder (driver roadmap §5.6) and are not slices here.

## 7. Order, relative to everything else

1. **Offline foundation alongside #838.** Follow the
   [joint tracker](BCIR_UNICODE_DATABASE_SLM_ROADMAP.md#database-delivery-tracker)
   from source registration through SLM-2–5, offline RAG and UC-9.
   The SLM-1 control stays pinned to UC-8b.
2. **Five paired builds.** Malayalam exercises AIS-1 epoch binding.
   Sinhala tests AIS-2 execution parity. Thai tests AIS-3 batching and
   cache isolation. Lao tests AIS-4 joins. Tibetan tests AIS-5 fused
   text processing. Keep each earlier profile as a regression control.
3. **Hangul and performance qualification.** Extend the bounded storage
   layout for Hangul, then measure complete training and retrieval runs
   before and after host-specific kernel and peephole changes. Retain
   portable fallbacks and compare to the reference before the UC-10 Han
   and UC-11 reconciliation work. AIS-6 keeps its driver prerequisites.
4. **AIS-7 to AIS-9 run with driver orders 2–7**: DMA, virtio, ACPI, PCIe, NVMe and the I1–I4
   IPC rungs. Rung I5 and the native processes come with the master kernel (order 13).

## 8. What this roadmap does not claim

- **No speed is claimed for any design here.** Every gain is measured by the slice that claims
  it, on the classes of the GEM+ measurement discipline (`exact`, `ratio`, `wall`), and a
  virtualized host's numbers stay TMSAO-4.
- **No learned component certifies anything.** Proposers, rankers and routers rank and propose;
  the verifier and K_BCIR's legality decide.
- **The corpus never becomes a dependency of the IR.** Every engine a service runs is IR-side,
  with its corpus-side twin as the oracle.
- **No code from a project under confidentiality terms is used**, and no external dataset is
  admitted without its license review and a pinned revision (UNICODE_ROADMAP §7.4's rule).
- **No agent may change what verifies it.** The proposed
  [language and systems roadmap](BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md) (2026-12-11) refines
  AIS-8's loop into typed program deltas (PTS-7) and proposes candidate law PTL17: no
  transformation may modify the verifier, the governing security policy or the proposing agent's
  own permissions. It is a proposal, not yet a law, and changes no slice here.
