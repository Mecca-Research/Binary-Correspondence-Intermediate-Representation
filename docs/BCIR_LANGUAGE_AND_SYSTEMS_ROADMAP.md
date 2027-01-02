# BCIR language and systems programs: program transformation, reflection, networking, memory and virtual environments

> **Status: proposed (2026-12-11); no slice in this document has landed.** It records the owner's
> design direction of 2026-12-11 (64 design pages shared that day) and places it against what the
> repository holds on `main` (`790bca0`). Every row below is labeled **built**, **in progress**,
> **planned** (scheduled in another roadmap) or **proposed** (new here), and a built row names the
> module or document that shows it.
>
> The owner's direction, in short: once the data-serialization interface is complete, BCIR becomes
> a backward-compatible interface definition language and a program transformation system. On that
> base it adds language features of its own, such as reflection, and its own approach to networking
> and virtualization. The result is meant to serve a coding-agent architecture in which models
> propose and BCIR's verifiers decide.
>
> It is a companion roadmap in the repository's authority order. It changes no law (R1–R25), no
> frozen ABI, no landed slice and no existing plan's identity or hash. The candidate laws it lists
> (PTL1–PTL17) are subsystem candidates, not R-laws. It sequences work that is partly owned
> elsewhere and does not take that ownership over:
> - the interface phase (IF-1–IF-25): [`BCIR_INTERFACE_PHASE_ROADMAP.md`](BCIR_INTERFACE_PHASE_ROADMAP.md);
> - UDSI's formats, providers and SI tests: [`BCIR_UNIVERSAL_INTERFACE_ROADMAP.md`](BCIR_UNIVERSAL_INTERFACE_ROADMAP.md);
> - the AI system and its agent loop (AIS-n): [`BCIR_AI_SYSTEM_ROADMAP.md`](BCIR_AI_SYSTEM_ROADMAP.md);
> - drivers, DMA, virtio-net and native networking: [`kernel/BCIR_DRIVER_KERNEL_ROADMAP.md`](kernel/BCIR_DRIVER_KERNEL_ROADMAP.md);
> - HAM and the memory fabric: [`kernel/BCIR_HAM_MEMORY_FABRIC.md`](kernel/BCIR_HAM_MEMORY_FABRIC.md);
> - the grammar compiler BCIR-GEN (GEN-n, GL1–GL16): `docs/languages/BCIR_GENERATOR_ROADMAP.md`,
>   which arrives with PR #838 (open at the time of writing) and is not on `main` yet.
>
> This document owns what none of them owns: the order and gates of BCIR-PTS, BCIR-RFL, the
> network layers and NET-n slices, federated and resource-centric memory, the virtual environment
> and sandbox profiles, and the whole-workload benchmark program with its coverage matrix.

## 1. The answer in brief

**What already exists** is more than the design pages assume in a few places, and less in others:
- The interface foundation is strong. Every ASN.1 encoding-rule family is built, with X.692 ECN in
  all three parts and laws R24/R25. [`encode_plan.py`](../bcir/asn1/encode_plan.py) already
  feeds several emitters one format-neutral value stream. K_BCIR selects encodings under a
  certificate ([`selection.py`](../bcir/asn1/selection.py)).
- The building blocks of a transformation system exist as separate parts:
  - an egg-style e-graph ([`kbcir/egraph.py`](../bcir/kbcir/egraph.py));
  - the incremental delta chain ([`kernel/BCIR_DELTA_CHAIN.md`](kernel/BCIR_DELTA_CHAIN.md));
  - declared alias facts and a whole-unit points-to analysis ([`kernel/BCIR_ALIAS_FACTS.md`](kernel/BCIR_ALIAS_FACTS.md),
    [`kernel/BCIR_ESCAPE_ANALYSIS.md`](kernel/BCIR_ESCAPE_ANALYSIS.md));
  - opt-in numerical contracts ([`research/BCIR_NUMERICAL_CONTRACT_AND_PRECISION_PROPAGATION_2026-11-23.md`](research/BCIR_NUMERICAL_CONTRACT_AND_PRECISION_PROPAGATION_2026-11-23.md));
  - the BCIR JSON program representation, phases P0–P6 ([`BCIR_JSON_PROGRAM_REPRESENTATION.md`](BCIR_JSON_PROGRAM_REPRESENTATION.md)).
- Simulation before hardware already works at one device's scale: U2's polled UART driver runs
  against the simulated 16550 ([`kernel/BCIR_UART_DRIVER_BLUEPRINT.md`](kernel/BCIR_UART_DRIVER_BLUEPRINT.md)).
- A WebAssembly lowering exists (`bcir.lower.wasm`, clang to Wasm, run under Node), and the static
  memory planner already computes phase-domain lifetimes ([`kbcir/static_memory.py`](../bcir/kbcir/static_memory.py)).

**What is missing** is the layer that joins those parts into a program model, plus everything about
networking, virtual environments and sandboxing:
- no Program Model, semantic analysis registry or transformation IR;
- no reflection of any kind;
- no socket, packet, DNS, QUIC or transport code (IF-24/IF-25 plan the first of it);
- no environment description, fault laboratory, record/replay or sandbox profile;
- no coverage matrix of format mechanisms, and no whole-workload benchmark beyond IF-9's five.

**The program is seven parts (§4), each with its own slices.** None of them starts before the
interface phase's backend (IF-4 to IF-6) lands, because every one of them consumes typed contracts,
generated codecs or certificates that the backend produces. §6 proposes an order; it is a proposal
for the owner, not a decision.

## 2. One architecture, eight responsibilities

The design pages draw the same picture several ways. Read top to bottom, it is one information
lifecycle with verification, resource authority and provenance running through every layer:

| Layer | What it does | Owned by | Status on `main` |
|---|---|---|---|
| Universal interface definition | Services, resources, schemas and effects as typed contracts | UDSI (§3) and IF-11 | **planned** (IF-11, UDSI-0/1) |
| Information representation | ASN.1, BCIR JSON and graph models of the same abstract value | ASN.1 rails; JSON program representation | **built** for ASN.1 and JER; native BCIR JSON contracts **planned** |
| Grammar and encoding definitions | ABNF, ECN, CSN.1 and foreign schemas | IF-5 (ECN part **built**), IF-12, IF-13; BCIR-GEN | **in progress** (PR #838) |
| Universal serialization backend | Compiled codecs, validation, typed sinks | IF-4 to IF-6 | **in progress** |
| Program Model and transformation | Recognize, represent, analyze and transform programs | BCIR-PTS, BCIR-RFL (§4.2, §4.3) | **proposed** |
| Execution, memory, persistence | StreamPack, HAM, the hybrid database | GEM/GEM+, HAM fabric, database roadmap | **built** foundations; physical HAM **planned** |
| Optimization | K_BCIR and GEM choose access, movement and execution | K_BCIR, GEM+ | **built** |
| Hardware, IPC and network channels | CPU, GPU, devices, remote nodes | driver roadmap; network layers (§4.4) | RuntimeChannel v1 **built**; networking **planned**/**proposed** |

The division of responsibility the pages settle on, kept here because later slices depend on it:
- **BCIR-GEN** recognizes structured languages.
- **BCIR-RFL** inspects them.
- **The Program Model** represents language-level meaning.
- **BCIR-PTS** analyzes and transforms programs.
- **ASN.1 and BCIR JSON** serialize and exchange typed representations.
- **The BCIR IR** defines computational semantics; **MLIR** implements its transformations and
  lowering.
- **K_BCIR** selects legal realizations; **GEM** schedules and executes; **HAM** places memory and
  moves data.
- **The network stack** distributes data and computation; **the kernel** enforces system-resource
  authority.
- **Verification** decides what is admissible across all of them.

## 3. Status ledger

| Piece | Status | Evidence or owner |
|---|---|---|
| ASN.1 encoding families, X.681–X.683, ECN, R24/R25 | **built** | `bcir/asn1/`; interface roadmap §1 |
| Real-world grammar corpus (IF-1), front-end refusals closed (IF-2) | **built** (2026-12-04) | interface roadmap §3 |
| Schema-driven random values (IF-3) | **built** (with #838) | `bcir/asn1/generate.py`, `bcir/asn1/admit.py`; interface roadmap §3 |
| cgen constructs (IF-4) | **built** (with #838) | `bcir/asn1/cgen.py`; interface roadmap §3 |
| cgen rules (IF-5) | **built** (with #838): aligned PER, DER out and BER in, grouped decode, and X.692's codec compiled to C (2027-01-01) | `bcir/asn1/cgen.py`, `cgen_der.py`, `cgen_ecn_codec.py` (the generator before it, an encoder alone, was retired 2027-01-02) |
| Generated codecs in the artifact path (IF-6) | **built** (with #838) | `bcir/asn1/realization.py`; interface roadmap §3 |
| Tooling: CLI, bit-layout report, security-regression corpus, checksum extension (IF-7) | **built** (with #838) | `tools/asn1/cli.py`, `bcir/asn1/layout.py`; interface roadmap §3 |
| ABNF ↔ ASN.1 interop levels A0–A4, GSER | A1 and GSER **built** (with #838: ABNF-5, ABNF-7); the other levels as designed | interface roadmap §3.1 |
| BCIR-GEN (GIR, BCIR-LEX, GL1–GL16) | GEN-0–GEN-5 and the parser rungs **built** (with #838); the later rungs proposed | [`languages/BCIR_GENERATOR_ROADMAP.md`](languages/BCIR_GENERATOR_ROADMAP.md) |
| UDSI representation layers L0–L7, format tiers 0–4, codec-op vocabulary, query pushdown, D-Bus topologies, RPC pipelining, `InterfaceContractV1` cost | **designed**, not built | UDSI roadmap §11 |
| Format coverage matrix | **proposed** | §4.7 (BENCH-1) |
| e-graph, egg-style extraction under K_BCIR cost | **built** | [`kbcir/egraph.py`](../bcir/kbcir/egraph.py) |
| Incremental re-planning and re-verification (delta chain) | **built** | [`kernel/BCIR_DELTA_CHAIN.md`](kernel/BCIR_DELTA_CHAIN.md) |
| Declared alias facts; whole-unit points-to for C | **built** for the elementwise kernel and the cfront subset | [`kernel/BCIR_ALIAS_FACTS.md`](kernel/BCIR_ALIAS_FACTS.md), [`kernel/BCIR_ESCAPE_ANALYSIS.md`](kernel/BCIR_ESCAPE_ANALYSIS.md) |
| Numerical contracts (storage, compute and accumulation roles) | **built** as an opt-in reference | `bcir/kbcir/precision_contracts.py` |
| Program structure in JSON (P0–P6) | **built** | [`BCIR_JSON_PROGRAM_REPRESENTATION.md`](BCIR_JSON_PROGRAM_REPRESENTATION.md) |
| Program Model, analysis registry, transformation IR, AI transformation loop | **proposed** | §4.2 |
| Reflection (RFL-L0–L5) | **proposed** | §4.3 |
| Packet, DNS, hosted UDP/TCP, HTTP/1.1, TLS | **built** (with #838); TLS 1.3 is research-grade | IF-23, IF-24, IF-25 |
| virtio-net and a native stack | **planned** | driver roadmap §5.6 row 3; interface roadmap §6 |
| Network layers NL0–NL8, NET-0–NET-17, Wasm guests | **proposed** | §4.4 |
| HAM planning, context-shard activation, provider-neutral fabric | **built** foundations; physical bindings **planned** | [`kernel/BCIR_HAM_MEMORY_FABRIC.md`](kernel/BCIR_HAM_MEMORY_FABRIC.md) |
| Static phase-lifetime memory planning | **built** | [`kbcir/static_memory.py`](../bcir/kbcir/static_memory.py) (`LIVENESS_DOMAINS`) |
| Federated memory, resource registry, leases, encoded memory | **proposed** | §4.5 |
| Simulated device (16550 UART) | **built** | U2, UART blueprint |
| Virtual environment, fault laboratory, record/replay, sandbox profiles | **proposed** | §4.6 |
| Bounded sandbox for the agent loop's tests | **planned** | AIS-8 |
| Comparator harness and five workloads | **built** (with #838) | IF-8, IF-9; `tools/compare/compare.py` |
| Whole-workload experimental program and Pareto frontier | **proposed** | §4.7 |

## 4. The programs

Each subsection gives the design in a page, then its slices. Every slice follows the repository's
rule: one PR, the slice id in the title, RED before GREEN, a fault entry for each new check, and the
exact gate output in the PR body. Where a slice names a UDSI milestone or an IF slice, that
roadmap's gates apply unchanged.

### 4.1 Interface definition and interop (owned elsewhere)

This program's base is the interface phase, and nothing here changes it. Three points from the
design pages matter to the rest of this document:
- **Tiers.** Tier 0 is foundational and finishes first: ASN.1, ECN, JSON/JER and ABNF, with a
  complete backend, canonical typed values, generated codecs and grammar bindings. Tier 1 is core
  interop and is already scheduled (CSN.1, XDR, CBOR/CDDL, Protobuf, XML, SDXF, MessagePack). Tiers
  2–4 follow by workload. The UDSI roadmap's §11.3 records the full ladder.
- **A0/A1 first.** Of the ABNF ↔ ASN.1 interop levels, A0 (shared byte buffers, cursor and
  validation utilities) and A1 (ABNF captures bound to ASN.1 abstract values) are marked
  immediate; A2–A4 come after. The interface roadmap's §3.1 records them.
- **The minimal deployed runtime.** The full toolchain is never a mandatory deployment. A provider
  declares its runtime operations, optional features, memory and hardware needs, transitive
  dependencies and resource ceilings, and a hosted provider (XML, Parquet, RPC) never enters a
  kernel, freestanding C or driver build. This is why IF-4 to IF-6, schema specialization, come
  first: everything below consumes their output.

### 4.2 BCIR-PTS: the program transformation system

**What it is.** A semantic subsystem, developed with the MLIR/K_BCIR optimization rail and the
ASN.1/BCIR JSON representation rail, that analyzes and transforms programs. It borrows from four
public systems, each for one thing:
- Coccinelle, semantic patching;
- DMS, generalized analysis and reengineering;
- JetBrains MPS, structured programming and language composition;
- MLIR, compiler transformation infrastructure.

**The logical pipeline.** These are representations, not a mandatory sequence of passes:
1. source languages (C, C++, ASN.1, JSON, DSLs), read by BCIR-GEN;
2. the **Program Model IR**: syntax trees, symbols, types and references;
3. the **Semantic Graph IR**: control flow, data flow, effects and contracts;
4. the **Transformation IR**: patterns, guards, actions and proof obligations;
5. the BCIR computational IR: claims, resources and phases, priced by K_BCIR;
6. target realizations: MLIR, LLVM, C, Wasm and native code.

Verification, provenance and transactional publication run underneath all six, and the
ASN.1/BCIR JSON rail runs beside them.

**The Program Model.** P = (N, E, T, S, A, C, Ω):

| Component | Meaning |
|---|---|
| N | entities and syntax nodes |
| E | structural and semantic relations |
| T | the type registry |
| S | the symbol and scope registry |
| A | semantic attributes and analyses |
| C | computational and behavioural contracts |
| Ω | version, provenance and governance |

**The representation rail.** Ten schemas, each one abstract contract with three projections:
BCIR JSON for authoring, ASN.1 DER for the canonical artifact, and MLIR for compiler execution.
The three must agree, with independent validation and parity:
- `ProgramModelV1`, `LanguageDefinitionV1`, `SemanticGraphV1`;
- `TransformationRuleV1`, `TransformationPipelineV1`, `TransformationCandidateV1`;
- `ProgramDeltaV1`, `TransformationCertificateV1`;
- `SourceMapV1`, `AnalysisRecordV1`.

**The semantic analysis registry.** The pages call this the largest engineering challenge, and the
repository agrees: the verifier, alias facts, memory placement and numerical contracts are
foundations, not whole-program source analysis. The registry holds name resolution, type inference,
control flow, data flow, dominance, alias and points-to, lifetime, effect, range, call-graph,
dependence and escape analyses.
- **Attribute grammars** integrated with BCIR-GEN compute them. Inherited and synthesized
  attributes form an explicit dependency graph, and GEM schedules it; for example,
  effects(f(x)) = effects(x) ∪ effects(f).
- **Recursive analyses** run as fixed-point solvers with explicit convergence or resource limits.
- **Edits invalidate only dependent facts.** This extends the delta chain's incremental
  re-verification and does not replace it.

**Equality saturation, by level.** The existing e-graph becomes one engine of several. An e-class
is only as trustworthy as its rules, and an equivalence needs a compatible arithmetic domain and
effect model. The levels:

| Level | Domain |
|---|---|
| E0 | integer expression algebra |
| E1 | typed bit-vector arithmetic |
| E2 | Boolean and predicate simplification |
| E3 | numerical-contract-aware arithmetic |
| E4 | tensor and matrix expressions |
| E5 | data-movement and layout candidates |
| E6 | restricted pure function compositions |
| E7 | selected effect-aware regions |

E6 and E7 need careful semantics. Mutation, API migration and security repair are not
equivalence-preserving and stay outside equality saturation.

**The engine federation.** The engines share contracts, provenance and verification, not one
algorithm:

| Engine | Used for |
|---|---|
| Tree rewriting | local AST changes |
| Graph rewriting | semantic restructuring |
| Equality saturation | equivalent-expression optimization |
| Control-flow matching (Coccinelle-style) | semantic patches |
| Polyhedral | loops and memory access |
| Model migration (MPS-style) | language evolution |
| Dialect conversion | compiler lowering |
| Schema transformation | ASN.1 and structured-data migration |

**The AI-assisted loop.** A model proposes a bounded, typed edit and never edits text directly:
1. **Inspect.**
2. **Propose** a typed `ProgramDelta` or transformation rule.
3. **Evaluate** its semantic and security obligations.
4. **Simulate** behaviour and cost.
5. **Verify**, independently.
6. **Publish** an authorized, immutable revision.
7. **Learn**: store the accepted transformation with its measured outcome.

An AI-generated transformation stays a proposal until independent verification and authorization
admit it. This is the same rule as master invariant 3 ("learning proposes; certificates dispose")
and AIS-8's agent loop, which this loop refines rather than duplicates. Alive2 is the independent
check for the transformations it supports once they are lowered to LLVM.

**Scope limit.** The first PTS is restricted to program artifacts and offline transformations. It
does not touch live databases or devices, and it distinguishes reversible from irreversible
changes.

**Candidate laws PTL1–PTL17.** These are experimental subsystem laws. None joins R1–R25 until it is
implemented and its relation to the R-laws is shown.

| Law | Requirement |
|---|---|
| PTL1 | stable, unique program identities |
| PTL2 | valid typed references |
| PTL3 | deterministic pattern interpretation |
| PTL4 | verified transformation preconditions |
| PTL5 | an explicit semantic-preservation contract |
| PTL6 | authorized observable effects |
| PTL7 | valid memory ownership and lifetimes |
| PTL8 | preserved ordering and dependency requirements |
| PTL9 | explicit ambiguity and conflict resolution |
| PTL10 | bounded transformation execution |
| PTL11 | incremental and full-analysis consistency |
| PTL12 | atomic publication or complete refusal |
| PTL13 | immutable transformation provenance |
| PTL14 | serialization and representation parity |
| PTL15 | preservation of required numerical guarantees |
| PTL16 | independent validation of transformation results |
| **PTL17** (proposed here) | **no transformation may modify the verifier, the governing security policy, or the permissions of the agent that proposed it.** The design pages state this rule in prose (§12 of the PTS pages) but leave it out of PTL1–PTL16; §6 proposes making it a law. |

**Slices.**

| Slice | What | Depends on | Gate |
|---|---|---|---|
| **PTS-0** | Threat model, scope (offline artifacts only) and the PTL registry as a document | — | docs governance |
| **PTS-1** | `ProgramModelV1` and `SourceMapV1` for the ASN.1 front end's own modules, in BCIR JSON and DER | IF-6, IF-11 | the JSON and DER projections decode to one abstract value; identities are stable under re-parse (PTL1, PTL2, PTL14) |
| **PTS-2** | The semantic analysis registry's first analyses over the cfront C subset: name resolution, types, control flow, data flow and effects, reusing G10's points-to | PTS-1, CSUB-2 | each analysis matches the existing cfront verdicts on every runtime unit the subset compiles; an edit invalidates exactly its dependents (PTL11) |
| **PTS-3** | `ProgramDeltaV1`, `TransformationCandidateV1` and atomic publication | PTS-1 | a delta applies or is refused whole (PTL12); provenance is immutable (PTL13) |
| **PTS-4** | The e-graph at E0–E2 behind PTL5's contract | PTS-3 | every extracted form is equivalence-checked against the input on random values; rules carry their own soundness witnesses |
| **PTS-5** | Schema transformation: ASN.1 module migration (version N to N+1) with extension-marker rules | PTS-3, IF-4 | old and new readers and writers interoperate over SI-03's evolution matrix |
| **PTS-6** | Control-flow matching (semantic patches) over the C subset | PTS-2 | patched units pass R1–R18 on the cfront rail and keep Clang equivalence |
| **PTS-7** | The AI-assisted loop on top of AIS-8, with PTL17 enforced by a check the agent cannot reach | PTS-3, AIS-8 | an agent-proposed delta touching the verifier, policy or its own permissions is refused before evaluation |
| **PTS-8** | E3–E5, numerical-contract-aware and layout candidates | PTS-4, RFL-4 | contract-preserving under the precision-contract reference |
| **PTS-9** | The remaining analyses (lifetime, range, dependence) and C alias/lifetime analysis beyond the subset | PTS-2 | §7's risk row: measured precision against Clang's analyses, with refusals where unsound |

### 4.3 BCIR-RFL: reflection

**What it is.** Reflection as six capability domains. They are not sequential stages, and BCIR does
not wait for any host language to add them. C++26's static reflection proposal inspires the first
two:

| Domain | What it reflects |
|---|---|
| RFL-L0 type | types, fields, enumerations, qualifiers and declarations |
| RFL-L1 structural | functions, syntax trees, symbols, scopes and language models |
| RFL-L2 computational | claims, operations, phases, dependencies and effects |
| RFL-L3 representation | ASN.1 schemas, JSON, binary layouts and serialization |
| RFL-L4 hardware | target ABIs, ISAs, memory tiers and device capabilities |
| RFL-L5 execution | verified plans, resource generations, telemetry and operational state |

**A reflected entity** is R(e) = (id, k, T, A, L, C, P, g):
- id is its stable identity and k its kind;
- T is its type and semantic information, A its attributes and annotations;
- L is its physical or logical layout;
- C is its computational contracts;
- P is its provenance and authority;
- g is its generation.

Reflection is built once, over one canonical type and entity registry, not once per front end.
BCIR-C, C++ and BCIR JSON all feed the same descriptors.

**Metaprogramming without textual injection.** A reflective program produces typed BCIR-PTS
operations or validated syntax nodes, never raw tokens:
1. reflect a type from the canonical registry;
2. enumerate its members as compile-time entity descriptors;
3. construct typed code (AST or Transformation IR nodes);
4. verify the generated program (types, effects, bounds and authority);
5. optimize it with K_BCIR;
6. emit C, LLVM, Wasm or a BCIR backend.

Reflection discovers structure, PTS generates and transforms, K_BCIR optimizes, and verification
admits.

**Reflection can add information but not legality.** With C = G(R(P), H, Θ) the candidate set that
reflection exposes:

K_RFL = min over π ∈ C ∩ Legal of M(π, H, Θ)

Reflection can only narrow or enrich what K_BCIR prices. It never widens the legal execution space.

**Where it pays first.**
- **RFL-L3 on ASN.1.** A reflected ASN.1 type generates validators, codecs, bit-layout reports
  and JSON views, which is IF-7's layout report generalized. This is the first major practical
  application.
- **Target-aware layout.** One C struct has different size, alignment and padding on each ABI
  (the pages' `Buffer` example). Those figures are illustrative natural-alignment values, not
  measurements, and the hardware registry can hold several candidate targets.
- **Numerical contracts.** A portable vector operation keeps T_storage ≠ T_compute ≠
  T_accumulator through every backend (scalar C, SSE/AVX, NEON/SVE, RVV, Wasm SIMD). FMA keeps its
  rounding semantics, and a logical vector may split across registers. This reinforces the
  existing precision-contract research rather than replacing it.

**MLIR.** The `bcir.meta.*` op families (`bcir.meta.type`, `bcir.meta.entity` and their
neighbours) are research specifications only. Nothing enters the ODS law before RFL-3's parity
gate.

**Slices.**

| Slice | What | Depends on | Gate |
|---|---|---|---|
| **RFL-1** | The canonical type and entity registry and R(e) descriptors for ASN.1 types (RFL-L0 over ASN.1) | IF-6, PTS-1 | descriptors are deterministic, content-addressed and match the schema model on every corpus module |
| **RFL-2** | RFL-L3: generated validators and layout reports from reflected ASN.1 types | RFL-1, IF-7 | generated validators agree with the constraint checker on IF-3's random values |
| **RFL-3** | RFL-L0/L1 over the cfront C subset, with target-aware layout per ABI | RFL-1, PTS-2 | sizes, alignments and offsets equal the C compiler's `sizeof`/`_Alignof`/`offsetof` on x86-64 and aarch64 |
| **RFL-4** | RFL-L4 and numerical contracts on reflected vector operations | RFL-3 | each backend's result stays within its declared contract |
| **RFL-5** | RFL-L2 over claims and phases | RFL-1 | reflection queries never change a plan's digest |
| **RFL-6** | RFL-L5 over plans, generations and telemetry, read-only | RFL-5 | a reflected generation is never stale; no write path exists |

### 4.4 Networking: the network layers and NET-n

**The layers.** The pages number them N0–N8. This roadmap names them **NL0–NL8**, because N0–N9 are
already the native port audit's rows (N3 is the ECN-in-C slice, N6 the incremental engine, N8 native
lowering). K_BCIR, verification, telemetry and resource governance run beside every layer.

| Layer | Responsibility | Examples |
|---|---|---|
| NL8 | workloads and applications | inference, training, database, services |
| NL7 | distributed orchestration | GEM+, shard placement, collectives |
| NL6 | artifact and application semantics | BCAB, BSHM, StreamPack, ASN.1 |
| NL5 | security and admission | identity, authorization, signatures, policy |
| NL4 | abstract transport channel | streams, datagrams, leases, completion |
| NL3 | protocol providers | QUIC, TCP/TLS, WebTransport |
| NL2 | packet and network processing | IPv4/IPv6, UDP, TCP, lwIP |
| NL1 | physical I/O adapters | sockets, io_uring, AF_XDP, virtio-net |
| NL0 | hardware resource substrate | NIC, PCIe, DMA, IOMMU, HAM |

**Isolation for network processing.** Parsers, data filters and inference stages run as Wasm guests
in a BCIR host process. Each guest has its own memory and sees only a capability-scoped host
interface to `TransportChannelV1`, with no implicit access to the NIC, DMA or host memory.
- WAMR and Wasmtime stay in the trusted computing base.
- OS processes or VM boundaries supplement Wasm where stronger isolation is required.
- Network permissions for future agents are enforced independently of the model's instructions
  or guardrails.
- The first QUIC profile disables 0-RTT application mutations, because early data can be replayed.
  Any later early-data use needs its own review.

**Relation to the repository.** IF-24 and IF-25 already plan the codecs and hosted transports, and
the driver roadmap plans virtio-net in row 3. NET-n does not replace them:
- NET-4 is IF-25's socket adapter seen from NL4;
- NET-5's TLS is IF-19 and IF-23;
- NET-15's virtio-net is the driver row.

**Slices**, as the pages give them:

| Slice | Deliverable | Promotion requirement | Relation |
|---|---|---|---|
| NET-0 | networking requirements, dependency audit and threat model | explicit trust boundaries and supported configurations | — |
| NET-1 | network resource registry and candidate laws | Python verifier and negative fixtures | — |
| NET-2 | `TransportChannel` ABI | C/Python lifecycle parity | extends RuntimeChannel v1 |
| NET-3 | deterministic loopback and fault simulation | bounds, cancellation and ownership tests | shares VENV-2's fault laboratory |
| NET-4 | hosted socket reference | cross-process data and control parity | IF-25 |
| NET-5 | authenticated TCP/TLS reference | identity, confidentiality and replay tests | IF-19, IF-23 |
| NET-6 | picoquic provider | independent QUIC interoperability | interface roadmap §6 defers QUIC "until a workload" |
| NET-7 | DistributedOrchestrator integration | two-node deterministic GEM parity | — |
| NET-8 | network cost calibration | measured profile tables and reproducible selection | — |
| NET-9 | WAMR and Wasmtime integration | capability and compartment isolation tests | SBX Wasm profile |
| NET-10 | WebTransport gateway | browser interoperability and origin authorization | — |
| NET-11 | optional io_uring backend | correctness parity and measured performance benefit | IF-25 (rung I3 comparator) |
| NET-12 | collective communication | MPI, Gloo or NCCL comparison where applicable | — |
| NET-13 | native NIC, DMA and IOMMU integration | physical hardware ownership and isolation evidence | driver order |
| NET-14 | AF_XDP qualification | dedicated deployment and security gates | — |
| NET-15 | lwIP, virtio-net or Unikraft | native and embedded network qualification | driver row 3 |
| NET-16 | adaptive network optimization | frozen learned policies with a deterministic veto | master invariant 3 |
| NET-17 | distributed resilience and recovery | multi-node security, fault and workload qualification | VENV |

### 4.5 Federated and resource-centric memory (GEM and HAM)

**Federated placement.** Across explicitly authorized nodes, memory is
M = ⋃ over n = 1..N of (M_cache ∪ M_RAM ∪ M_GPU ∪ M_storage).
- Each resource keeps its own access authority, consistency model, capacity, latency and failure
  behaviour.
- Remote memory never masquerades as local memory.
- The planner needs explicit communication claims, synchronization dependencies and transfer
  costs. GEM can then choose local or remote compute, data movement, recomputation or
  checkpointing on the whole system's cost.

**A resource-centric memory abstraction.** A logical resource reference goes through a resource
and capability registry (identity, generation and permissions), then through HAM's placement and
translation (residency, route and synchronization). It reaches CPU RAM, GPU HBM, CXL memory, NVMe,
remote RAM or Wasm memory, each with its own access and protection mechanism.
- Not every resource is directly addressable or hardware-coherent. NVMe needs explicit I/O, GPU
  memory may need device-specific synchronization, and remote memory adds latency, authority and
  failure. Those differences stay part of the resource contract.
- **No per-access registry lookup.** BCIR verifies a whole access region once, establishes a
  bounded lease, and lowers repeated legal accesses to ordinary loads and stores. A tight
  numerical loop is checked before it runs, not at every element.

**What BCIR knows that an MMU does not:**

| BCIR knows | Memory-management opportunity |
|---|---|
| tensor shape | allocate compatible contiguous regions |
| data type | select alignment and physical layout |
| execution dependencies | anticipate future accesses |
| resource lifetime | reuse memory once it is safely retired |
| read/write effects | identify immutable regions |
| precision contracts | select permitted storage representations |
| content digests | share identical immutable artifacts |
| hardware topology | select memory tiers |
| phase boundaries | schedule prefetching and eviction |

The rule is to keep that information through lowering as memory-management metadata instead of
discarding it.
- **Phase-lifetime reuse.** It builds directly on the static planner's `phase` liveness domain
  and HAM residency. Reuse requires every alias and every outstanding device operation to be
  retired first.
- **Cross-security-domain deduplication is restricted**, because timing and deduplication
  behaviour can themselves leak information.
- **Encoded memory.** An inactive resource can stay in compact encoded form:
  - cold records as COER;
  - hot records as a validated direct-access layout;
  - immutable arrays as a columnar or tensor-native layout;
  - sparse indexes as a compressed graph;
  - checkpoints as content-addressed encoded blocks.

  On access, the planner decodes the whole resource, reads one eligible field, or reconstructs
  only the needed part. This is UDSI's query pushdown applied to memory.

**Slices.**

| Slice | What | Depends on | Gate |
|---|---|---|---|
| **FMEM-1** | The resource and capability registry: identity, generation and permissions for the existing HAM resources | — | a stale generation or missing permission is refused on both rails |
| **FMEM-2** | Region verification and bounded leases lowered to plain loads and stores | FMEM-1; DMA's lease laws | the lowered loop has no per-access check, and an out-of-lease access is refused before execution |
| **FMEM-3** | Phase-lifetime reuse across device operations | FMEM-1 | reuse only after every alias and outstanding operation retires, under fault injection |
| **FMEM-4** | Encoded inactive resources (COER, direct view, columnar) with access-time realization choice | FMEM-1, IF-6, BENCH-2 | every realization returns the same abstract value; selection is reproducible from the recorded profile |
| **FMEM-5** | Federated placement across two nodes with explicit communication claims | FMEM-1, NET-7 | remote resources never take a local-memory path; two-node GEM parity |

### 4.6 The virtual environment, the fault laboratory and sandboxing

**The idea.** The same admitted workload runs through one virtual-environment interface (resources,
events, capabilities and time) against either a simulated provider or a physical one:
- the simulated side has a virtual network, memory and devices and a deterministic clock;
- the physical side has the real network, memory and devices and the hardware clock;
- behavioural parity and evidence comparison sit between them.

The simulated 16550 UART already does this for one device. This program generalizes it, so parts of
the kernel can be developed and qualified before their hardware is available.

**An environment as data.** E = (S0, H, A, Φ, F, T, R, Π):

| Component | Meaning |
|---|---|
| S0 | initial computational state |
| H | virtual hardware and topology |
| A | admitted computational artifacts |
| Φ | state-transition rules |
| F | scheduled or conditional faults |
| T | virtual time and event ordering |
| R | resource constraints |
| Π | security and verification policy |

- **The environment graph** is G_env = (V, E, Φ, Π). Nodes are entities, resources and devices;
  edges are permitted communication, memory access, dependencies and ownership, and carry
  authority, capacity and cost.
- **A missing edge is a declared prohibition**, which an independent enforcement mechanism must
  make effective.
- **Faults are graph changes**, and the environment evolves by S_{t+1} = Φ(S_t, a_t, f_t):
  - a network failure disables an edge;
  - a device failure changes a node's availability;
  - a memory fault invalidates a resource generation;
  - a security restriction removes an authority.

**Four experimental schemas**, authored in JSON, validated against ASN.1, encoded in COER or ECN,
and executed by the Python or the C reference engine:
- `EnvironmentManifestV1`: the initial environment and its virtual resources;
- `ScenarioPlanV1`: events, faults and workload operations;
- `StateSnapshotV1`: recoverable computational state;
- `ExecutionTraceV1`: observations, transitions and verification evidence.

**The deterministic fault laboratory.** The pages' example is a message channel between two nodes
with a seeded failure rate, a virtual one-way latency, a retry interval and a six-attempt limit. The
same parameters reproduce the same sequence, and the example is explicitly neither a TCP
implementation nor a statistical benchmark. The more important capability is recording the
state-transition trace and replaying it.

**Sandbox profiles.** These are profiles chosen by need, not one replacement for existing isolation
technology. The technologies are not interchangeable: each protects against different failures and
trusts different components.

| Profile | Isolation mechanism | Intended use |
|---|---|---|
| Semantic | verified operations and resource contracts | compiler and artifact validation |
| Simulation | virtual resources and deterministic events | testing and research |
| Bytecode | validated instructions and checked memory access | portable BCIR programs |
| Wasm | linear memory and restricted host imports | untrusted modules |
| Process | OS permissions, syscall restrictions and resource limits | hosted applications |
| MicroVM | hardware virtualization and minimal device models | stronger workload isolation |
| Capability | hardware-enforced fine-grained authority | a future secure BCIR kernel |
| Confidential VM | protected guest memory and attestation | sensitive remote computation |

The public references to study, one aspect each:
- FoundationDB: deterministic distributed-system simulation;
- QEMU: machine emulation, device models and replay;
- Firecracker: minimal hardware-backed microVMs;
- Wasmtime: portable execution isolation and host interfaces;
- seL4: formally verified kernel security properties;
- CHERI: hardware capabilities and compartmentalization.

**Contract-defined sandboxing** is the distinguishing feature. BCIR compiles a sandbox
configuration from a workload's actual requirements. Each computation carries claims
C_i = (O_i, I_i, R_i, D_i, E_i, V_i):
- O_i, the operation;
- I_i, its input resources, and R_i, its output resources;
- D_i, its execution dependencies;
- E_i, its authorized effects;
- V_i, its verification obligations.

GEM schedules the claims, HAM manages their resources and K_BCIR selects their legal realization.
The realizations (interpreter, native CPU, Wasm, GPU, accelerator or remote node) must compute
equivalent results.

**Slices.**

| Slice | What | Depends on | Gate |
|---|---|---|---|
| **VENV-0** | The environment model, G_env and the threat model as a document | — | docs governance |
| **VENV-1** | `EnvironmentManifestV1` and `ScenarioPlanV1` in ASN.1 and BCIR JSON | IF-6, IF-11 | JSON and COER decode to one abstract value; malformed manifests refused with bounds |
| **VENV-2** | The deterministic fault laboratory over RuntimeChannel loopback, with seeded faults and virtual time | VENV-1 | same seed, same trace, byte for byte, on both rails; also serves NET-3 |
| **VENV-3** | `StateSnapshotV1`, `ExecutionTraceV1`, and record/replay | VENV-2 | a replayed trace reproduces every transition; a tampered trace is refused |
| **VENV-4** | The UART simulator recast as the first VENV provider | VENV-2 | U2's driver passes unchanged against the generalized provider |
| **VENV-5** | Contract-defined sandbox configuration for the Simulation and Process profiles | VENV-1, AIS-8 | an undeclared effect is refused by the enforcement mechanism, not only by the planner |
| **VENV-6** | The Wasm profile | VENV-5, NET-9 | capability and compartment isolation tests |
| **VENV-7** | MicroVM, capability and confidential profiles | driver order; hardware access | explicit, documented skips until real hardware exists |

The MicroVM profile's first platform-facing use is the **BCIR platform VM** (PVM-0–PVM-7, proposed
2026-12-23). It quarantines the platform's AML, vendor drivers and anything else that triggers SMIs
in their own guest, and forwards only certified SMI requests. Its records, `SmiRequestV1` among them,
are VENV schemas, and its quarantine snapshots are `StateSnapshotV1`s
([`kernel/BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md`](kernel/BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md)).

### 4.7 The benchmark program and the coverage matrix

**Measure whole workloads, not encode and decode in isolation.** The experiments the pages propose:

| Experiment | Comparison |
|---|---|
| small control messages | COER, PER, XDR, Protobuf |
| schema-free structured data | CBOR, MessagePack, JSON |
| compiled JSON | BCIR candidate, Smile, UBJSON, existing codecs |
| XML interchange | XML, Fast Infoset, EXI |
| immutable nested records | Avro, FlatBuffers, Cap'n Proto |
| numerical batches | Arrow, BCIR-native tensor views |
| selective analytical queries | Parquet, Arrow, BCIR candidate |
| local IPC | D-Bus reference, direct channel, shared memory |
| remote call chains | conventional RPC, pipelined RPC |
| graph interchange | ASN.1 graph projection, OGDL Binary |

**Every experiment measures eight dimensions:**
- speed: encode and decode time, query latency, throughput;
- memory: peak residency, allocation count, copying;
- representation: serialized bytes, metadata overhead;
- compilation: generator time, generated binary size;
- compatibility: independent interoperability and evolution;
- security: bounds, malformed input and authority checks;
- reliability: truncation, fragmentation and failure recovery;
- hardware: CPU cycles, cache behaviour and energy, where available.

**The objective is a Pareto frontier, not a winner.** A format that wins on compactness may lose on
access latency, and one that suits desktop analytics may not fit a 64 KiB embedded system. K_BCIR
should make those distinctions measurable.
- **The proposed cost.** K_BCIR^UDSI = min over π ∈ L of C_H(π, Θ), subject to R(π, Θ) ⪯ B(H, Θ),
  where π = (S, E, L, M, Q, T). C_H weights encoding, decoding, memory, query, network, storage,
  compilation and verification cost. For write-once, read-many data,
  C_total = C_write + N·C_read + C_storage + C_transfer, so K_BCIR can choose between decoding now,
  a validated view, an index, a native layout or a columnar layout.
- Both formulas are a **proposed mapping** onto K_BCIR's normative cost vector, not a replacement
  for it (PR #838 UDSI §11.7 records the same caveat).

**Reuse the existing gates; add no competing framework.** IF-8's comparator harness, IF-9's claim
rule and UDSI's SI-06 frontier already define independent comparators, A/A controls, paired
measurement and the rule for when "faster" or "smaller" may be claimed. The experiments above extend
their workload list and change none of their rules.

**The coverage matrix comes before any new binary operation.** Many mechanisms of foreign formats
are already expressible through an ASN.1 encoding rule or ECN. The matrix records, for each
mechanism and format, one of:
- expressible today, and by which rule;
- expressible with a declared ECN module;
- needs a new codec operation;
- out of scope.

Mechanisms include varints, zigzag, tagged fields, dictionaries, offsets, columnar runs and
presence bits. The proposed codec-op vocabulary (PR #838 UDSI §11.4) grows only from the third
column.

**Slices.**

| Slice | What | Depends on | Gate |
|---|---|---|---|
| **BENCH-1** | The coverage matrix as a data file with its checker | — | every "expressible" cell names a rule or ECN module that a test encodes with |
| **BENCH-2** | The experiment registry: the ten experiments, each with its pinned comparator, abstract values and consumer, run through IF-8's harness | IF-8 | the A/A control stays in band; every comparator decodes to the same abstract value or the row is refused |
| **BENCH-3** | The eight dimensions recorded per row, with the frontier computed from the records | BENCH-2 | the frontier reproduces from the raw records; no claim appears outside IF-9's rule |
| **BENCH-4** | The measured profile feeding K_BCIR's encoding selection on the training host and one aarch64 runner | BENCH-3, IF-6 | selection reproduces from the recorded profile; selection changes no legality verdict |

## 5. Dependencies

```mermaid
flowchart TD
    IF46["IF-4 to IF-6: backend, rules, artifact path"] --> IF11["IF-11: contract registry, BCIR JSON"]
    IF46 --> B1["BENCH-1: coverage matrix"]
    IF8["IF-8 / IF-9: comparators and claim rule"] --> B2["BENCH-2 to BENCH-4"]
    B1 --> B2
    IF11 --> V1["VENV-1: environment schemas"]
    V1 --> V2["VENV-2 / NET-3: fault laboratory"]
    V2 --> V3["VENV-3: record and replay"]
    IF11 --> P1["PTS-1: Program Model"]
    P1 --> R1["RFL-1: type registry over ASN.1"]
    R1 --> R2["RFL-2: RFL-L3 on ASN.1"]
    P1 --> P2["PTS-2: analysis registry on the C subset"]
    P1 --> P3["PTS-3: ProgramDelta, atomic publication"]
    P3 --> P7["PTS-7: AI loop with PTL17"]
    AIS8["AIS-8: agent loop"] --> P7
    IF25["IF-24 / IF-25: codecs, hosted transports"] --> N4["NET-4, NET-5"]
    V2 --> N4
    DRV["driver row 3: virtio-net, DMA"] --> N13["NET-13 to NET-15"]
    F1["FMEM-1: resource registry"] --> F2["FMEM-2 to FMEM-5"]
    DRV --> F2
```

**Phases**, relative to the master order:
1. **Now: the interface phase** is unchanged. IF-4 to IF-6 first; this program has no slice that
   can usefully land before them, except the documents PTS-0 and VENV-0 and the data file BENCH-1.
   IF-4 to IF-7 landed with #838, which opens this gate.
2. **With stage D (IF-11 onward):** PTS-1, RFL-1, RFL-2, VENV-1 and VENV-2 (with NET-3),
   BENCH-2 once IF-8 lands.
3. **With the foundation phase:** PTS-2 to PTS-5, VENV-3 and VENV-4, FMEM-1, NET-0 to NET-2.
4. **With the driver order:** NET-4 onward, FMEM-2 to FMEM-5, VENV-5 onward, PTS-7 after AIS-8.

## 6. Suggested order (proposal for the owner, not a decision)

This order was suggested in conversation on 2026-12-11. It is recorded here for the owner to accept,
change or reject; nothing in §4 depends on accepting it.

1. **Finish IF-4 to IF-6 first.** Every program here consumes typed contracts, generated codecs or
   selection certificates, and the minimal deployed runtime depends on schema specialization.
2. **Then the benchmark harness and the coverage matrix, feeding K_BCIR** (BENCH-1 to BENCH-4 on
   IF-8). The matrix keeps the codec-op vocabulary from growing ahead of evidence, and measured
   profiles give K_BCIR something real to select on. A first measurement can be COER, DER and JER
   decode on the constrained training host.
3. **A0 and A1 as the first interop slice.** Shared buffers and cursors, then ABNF captures bound
   to ASN.1 values, before any A2–A4 work or GSER.
4. **Then the simulation schemas** (VENV-1 to VENV-3), because the fault laboratory serves NET-3,
   the drivers and the agent loop alike.
5. **Make "a model cannot modify the verifier or its own permissions" a law (PTL17)**, enforced by
   a check outside the agent's reach, before any AI-assisted transformation runs (PTS-7).
6. **RFL-L3 on ASN.1 as the first reflection level** (RFL-1, RFL-2). It reuses the strongest part
   of the tree and generalizes IF-7's layout report.
7. **Treat C alias and lifetime analysis as the largest risk** (PTS-2, PTS-9). Plan it with the
   most margin and gate it against Clang's own analyses.

### 6.1 The phase after the interface phase (the owner's direction, 2026-12-31)

The owner has named the next build phase. It starts after #838 has merged, and it is a phase of experiments:
each one ends in a measurement or a negative result, and nothing of it is built yet. The ids below are
proposals, and so is the wording of each test.

**A. Serialization without a parser.** What is stored or sent is the structure itself, and a reader takes what
it needs from its place.

| Id | The owner's term | What it means here | What there is to stand on | What the experiment has to show |
|---|---|---|---|---|
| PLS-1 | Direct structural encoding | An encoding whose fields have fixed places, so that reading is a load and not a decoding | `bcir/asn1/views.py`: fixed COER records and fixed arrays under UPER and COER, held to the decoder; `layout.py`; the placement record ([`research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md`](research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md)) | The same for records with parts of varying size, behind a table of offsets: the answers of the decoder, and the cost of the table against a decoding, on both host classes |
| PLS-2 | Zero-copy serialization | A writer fills the ring or the shard in place and a reader reads it there, with no value between them | The views' setters and `write`; borrowed views of the hand-off plane (G16); BTKS shards | A shard written and read in place keeps its digest; tokens read in a window against the native array |
| PLS-3 | Canonical identifier resolution | A reference is an identifier that a definition has for good, not a spelling that is looked up each time | `identity.schema_identity` (two schemas are one); one meaning in any order of a module's assignments; digests of canonical octets as addresses | One identifier for one definition, whatever it is called and wherever it stands, across two front ends |
| PLS-4 | Syntax-agnostic persistence | What is kept is the structure with its schema's identity; each notation is a projection of it | `tool.transcode` over twelve rules; DER as what is kept; canonical JER; the contract registry (IF-11) | Every projection of an artifact leads back to the same canonical octets, for artifacts of the IR as it does for ASN.1 values |

**B. Compilation without a parser in its way.** A front end hands over a structure, and later stages never
read text again.

| Id | The owner's term | What it means here | What there is to stand on | What the experiment has to show |
|---|---|---|---|---|
| PFC-1 | Direct IR ingestion | The IR comes in as its structure, not as text that is parsed once more | The ASN.1 projections of StreamPack and the execution plan; `runtime/c/bcir_asn1_streampack.h`; lookup programs as DER (AIS-2) | The time from a front end's output to a verified plan with and without the text step, and one digest for both ways |
| PFC-2 | Projectional and structural editing | An edit changes the structure; the text is printed from it | BCIR-GEN's grammars and the printers of the front ends (a printed module parses to itself); the delta chain; incremental re-verification; §4.2's PTS | An edit given as a delta of the structure is verified again without a parse, with the verdict of a full run |
| PFC-3 | Multi-language front-end unification | C, ASN.1, ABNF, CSN.1, ECN and the schema languages of the peer formats lower to one structure | The front ends of the interface phase; cfront on both rails; the contract registry | Two front ends that describe one interface give one contract, by its identity |
| PFC-4 | Deterministic verification | A verdict is a function of the structure's canonical octets, and can be replayed | R1–R25 on two rails; selection certificates and `realization.replay`; TMSAO certificates | The same digest gives the same verdict on every host, and a certificate replays it |

**C. What the phase leads to.** Native kernel development (the driver roadmap's native-kernel track), and a
first native code generator of BCIR's own. The second reopens a recorded decision:
[`BCIR_NATIVE_OBJECT_GATE.md`](BCIR_NATIVE_OBJECT_GATE.md) defers BCIR-native instruction selection and says
what would warrant it (G1 to G4) and what ends an experiment (S1 to S4). By the owner's direction the
experiment is taken, and those criteria judge it:

- the same plan goes through the resident path (C23 or LLVM IR, then clang and llc, which is what BCIR has
  today) and through the native emitter;
- what is compared is the time from a plan to runnable code, the size of the code, the time of the code that
  runs, and parity on the differential net (G4);
- a comparison counts as the interface phase's measurements do: on both host classes, as a paired ratio whose
  interval excludes 1;
- the experiment keeps to a target whose realizations are a finite table (G3), and ends where it needs general
  register allocation or scheduling (S2).

What BCIR depends on today is stated where it binds: the law rail needs one coherent LLVM and MLIR major, the
LLVM lowering covers one elementwise claim, and `bcir-aot` is partial (`docs/BCIR_LANGREF.md`,
`docs/PARITY.md`). The experiments are what shows which of these limits are LLVM's and which are BCIR's own.

## 7. Where the design pages and the repository disagree

| Point | Design pages | Repository | How this roadmap handles it |
|---|---|---|---|
| Network layer names | N0–N8 | N0–N9 are already the native port audit's rows (N3 ECN in C, N6 incremental engine, N8 native lowering) | renamed NL0–NL8 (§4.4); slice ids NET-n are unused and kept |
| MIME | MIME and S/MIME as one workload, with "future IF-19–IF-22 providers" | no IF slot is MIME alone: MIME's grammar is IF-12 (RFC 2045), S/MIME is IF-22 over IF-19's provider, CMS is IF-21 | consistent; no new slot proposed |
| Networking order | NET-0 to NET-17 as one ladder | IF-24/IF-25 plan codecs and hosted transports; QUIC and HTTP/2 and /3 "wait for a workload"; virtio-net is driver row 3 | NET-n maps onto those rows (§4.4) and does not reorder them; NET-6 (QUIC) still needs its workload |
| Benchmarks | a new experimental program of ten experiments | IF-8, IF-9 and SI-06 already own comparators and the claim rule | an extension of those gates (§4.7), as the pages themselves ask |
| Coverage matrix | "establish a coverage matrix before adding binary operations" | absent on `main` and in PR #838 | proposed as BENCH-1 |
| K_BCIR^UDSI and WORM cost | a cost function for format selection | K_BCIR's normative cost vector is unchanged | a proposed mapping only |
| Candidate laws | GL1–GL16, PTL1–PTL16 | R1–R25 are the only verifier laws | candidates, labeled as such; GL is owned by PR #838 |
| Agent permissions | stated as prose in the PTS pages, not as a PTL law | AIS-8 refuses candidates that fail verification, but no law protects the verifier from the agent | proposed PTL17 (§4.2) |
| Fault simulation | appears twice: NET-3 and the virtual environment | neither exists | one laboratory (VENV-2) serving both |
| Reflection | inspired by C++26 | no reflection, and no C++26 dependency anywhere | a BCIR-native registry; C++26 is a reference, not a dependency |
| The ITS "smaller and faster" result | the recent ASN.1 size and performance win | a scoped `ratio` result until IF-8/IF-9 (interface roadmap §4.1) | no general claim made here |
| Status of BCIR-GEN, IF-3, IF-4, A0–A4, UDSI §11 | described as current | on PR #838's branch, not on `main`, when this was written | §3's ledger has what landed with #838 and what stays a design |

## 8. Risks

| Risk | Control or stop condition |
|---|---|
| The analysis registry is far larger than it looks; C alias and lifetime analysis above all | PTS-2 starts on the cfront subset and reuses G10; PTS-9 is gated against Clang, with refusal where unsound |
| An agent edits its own guardrails | PTL17 enforced outside the agent's reach before PTS-7; master invariant 3 stands |
| The e-graph is trusted beyond its rules | each rule carries a soundness witness; E6/E7 wait for an effect model |
| Reflection becomes a second type system | one canonical registry; reflection queries never change a digest |
| The benchmark program competes with IF-8/IF-9 | it reuses their harness and claim rule and adds rows only |
| Networking duplicates IF-24/IF-25 or the driver rows | NET-n maps onto them (§4.4) |
| Simulation is mistaken for hardware evidence | simulated results stay functional evidence; hardware gates stay explicit skips ([`BCIR_TARGET_ACCESS.md`](BCIR_TARGET_ACCESS.md)) |
| Deduplication or shared memory leaks across security domains | restricted by default; any sharing is a declared, authorized edge in G_env |
| Scope swallows the project | the PTS is offline-only first; every program waits for IF-4 to IF-6 |

## 9. What this roadmap does not claim

- **Nothing here is implemented.** Every row marked proposed is design only.
- **No speed, size or isolation claim is made.** The byte counts and timings in the design pages
  (for example the transcoding and integer examples, and the fault laboratory's trace) are
  illustrative calculations, not measurements. Claims follow the interface roadmap's §4.3 rule.
- **No candidate law is a verifier law.** GL and PTL laws join R1–R25 only by their own slice,
  with parity on every rail.
- **No in-tree network, cryptographic or sandbox component is called secure** without an external
  review.
- **No corpus, comparator, test suite or external project enters the tree without its license
  reviewed**, and nothing from material under confidentiality terms enters the tree, a commit or a
  PR. Every external system named here is cited from public sources.

## Sources

Public references the design pages build on, cited by name and standard number:
- **Program transformation.** Coccinelle (semantic patches for C); Semantic Designs' DMS Software
  Reengineering Toolkit; JetBrains MPS; MLIR; egg (Willsey et al., "egg: Fast and Extensible
  Equality Saturation", POPL 2021); Alive2 (Lopes et al., PLDI 2021).
- **Reflection.** WG21 P2996, "Reflection for C++26".
- **Grammars and protocols.** re2c and the TDFA papers (Laurikari 2000; Trofimovich 2017);
  RFC 5234, RFC 7405 (ABNF); RFC 2045 (MIME); RFC 8551 (S/MIME 4.0); RFC 9000 (QUIC); RFC 9846
  (TLS 1.3); RFC 9804 (SPKI S-expressions).
- **Formats.** ITU-T X.680–X.697 (ASN.1 and its encoding rules); X.891 (Fast Infoset); W3C EXI;
  Apache Arrow, Parquet and Avro; FlatBuffers; Cap'n Proto; OGDL.
- **Networking and isolation.** picoquic; lwIP; Unikraft; AF_XDP; io_uring; WAMR and Wasmtime;
  FoundationDB's simulation testing; QEMU; Firecracker; seL4; CHERI.
