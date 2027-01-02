# What the Python oracle still holds that belongs in C or C++, and where K_BCIR's solver should grow (2026-11-09)

> Dated, non-normative audit of `main` at 779d500 (after #825, with #826's roadmaps).
>
> It answers two questions the owner asked:
> 1. Which components of the Python oracle should already have a C or C++ realization in the
>    current build and do not?
> 2. Should the K_BCIR solver grow in C or in C++, and should more components be built in C++
>    at all, given that the C++ rail has stayed thin throughout the build?
>
> The placement rule it applies is the migration proposal's
> ([`BCIR_TMSAO_ASN1_JSON_DRIVER_PROPOSAL.md`](BCIR_TMSAO_ASN1_JSON_DRIVER_PROPOSAL.md) §8.1)
> and the C ↔ C++ boundary's ([`../languages/CPP_HANDOFF_BOUNDARY.md`](../languages/CPP_HANDOFF_BOUNDARY.md)).
> Every "has a twin" and "has none" below was read from the source, not from a summary.

## 0. The answers

**1. Fifty-four oracle modules (about 35,000 of the oracle's 162,000 non-test lines) should gain
a native realization.** None of them breaks a native artifact that runs today; Tier 1 limits
what those artifacts can do (native inference, for one, cannot read text). They fall into three
tiers:
- **Tier 1, needed by a native path the current build already has or has committed to**
  (16 modules): the MC1 StreamPack and BCAB disassembler, the two tokenizers, the event
  transducer, and ECN's executable codecs.
- **Tier 2, the C++ toolchain** (31 modules): the GEM+ solver portfolio, the incremental
  engine, the ASN.1 host compiler, the native kernel lowering and the memory fabric. These
  remove Python from the offline toolchain; the runtime does not wait on them.
- **Tier 3, gated on a consumer that does not exist yet** (7 modules): paged KV and serving,
  the device manifest, DMA and event phases, telemetry export and budgeted selection.

Everything else the inventory lists as Python-only stays in Python, by the placement rule, or
already has a realization the inventory does not count (§2).

**2. Grow the K_BCIR solver in both languages, split by where it runs, not by preference.**
- **The online core stays in C.** `bcir_kplan.c` is already the native K_BCIR planner. It is
  freestanding, heap-free and libc-free, takes caller-lent scratch, does exact 128-bit
  arithmetic and reproduces the Python plan byte for byte. That is what a driver, a
  microkernel or a live re-plan at a quiescent boundary needs, and C++ would add nothing
  there.
- **The offline solver portfolio goes to C++23.** That means the exact schedulers, the CSP/ILP
  rail, the joint schedule × memory optimum, regions and dataflow, exact static memory, data
  movement and the incremental engine. They are search over growing graphs. In C each one
  needs hand-written hash tables, heaps, dynamic arrays and graph stores, which is where the
  memory-safety defects of this repository have lived.
- **C++ does not cost the memory control.** Written as arena-backed C++23 (injected
  `std::pmr` resources, `std::expected` instead of exceptions, no global constructors, a C ABI
  façade), it keeps the same control C gives and adds RAII teardown and typed ownership.
- **This does not break the boundary's rule that C++ never computes a verdict.** The solver
  proposes plans; the C and MLIR verifiers, which share no code with it, decide them.

So: **keep the Python/C route for everything that runs on the target, and start building the
hosted toolchain in C++.** Do not move existing C to C++. §4 gives the reasoning and the rules.

## 1. Method and the baseline

| Tree | What | Lines |
|---|---|---|
| `bcir/` (tests excluded) | the oracle: 313 modules | 161,986 |
| `runtime/c/` | the C rail: libraries and tools / everything with tests, fuzzers and C-front fixtures | 55,060 / 81,590 |
| `runtime/cpp/` | the C++17 seam: hand-off (G16), the orchestrator, the JER SIMD and structural index (J5), with tests | 3,572 |
| `mlir/lib`, `mlir/tools` | the C++23 law rail: the dialect, `bcir-opt` and its passes | 13,181 |

The method:
1. Every oracle module was cross-referenced against every C, C++ and MLIR source that names
   it, together with how many oracle modules and tools import it and its docstring
   (a script over `git ls-files`).
2. The generated oracle inventory ([`../BCIR_ORACLE_INVENTORY.md`](../BCIR_ORACLE_INVENTORY.md),
   CXX0) supplied the C twins.
3. Each candidate was then checked in the code: its consumers, what the nearest native unit
   implements, and what `PARITY.md` declares.

## 2. What is already native, including what the inventory misses

The inventory counts **45 modules with a C twin**: a C unit counts only when its leading comment
names the module. Read from the sources, the native coverage is wider:

- **The MLIR rail holds C++23 realizations the inventory never reads.** It holds the 12-axis
  cost model (`-bcir-cost-model`), the min-plus plan (`-bcir-plan`) and the budgeted selections
  (`-bcir-rcsp`, `-bcir-rcsp-plan`). It also holds the EFT schedule (`-bcir-schedule-eft`) with
  scheduled pricing and its re-selection sweep (`-bcir-overlap`, `-bcir-overlap-optimize`).
  Beside those are bundle, fusion, layout pivot, sensing, CIM/DVFS, cache contention, the
  allocation pool, the GEM operator costs and lowerings, and the verifier over R1–R25. The A/B
  audit's `sched_eft` and `sched_tokens` rows read "Python-only" in the inventory, but
  `PARITY.md` holds them to `-bcir-schedule-eft` and `-bcir-async`. `sched_waves`'s concurrency
  model has its law-rail form as the lane segment's `affinity` and `unroll` attributes.
- **48 of the 270 modules listed as Python-only have an MLIR counterpart**: a dialect op, a law
  or a pass.
- **16 more sit under a package-level C twin**: `bcir_cfront.c` mirrors the C front end and
  `bcir_make.c` mirrors BCIR Make.
- **Some C units mirror a module without naming it.**
  - `bcir_artifact_bundle.c` is BCAB v1's reader and variant selection: `bcir_ab_open`,
    `bcir_ab_get`, `bcir_ab_select`.
  - `bcir_q4_kernel.c` is `kbcir.lowbit`'s packed Q4 (the BCIRQ4T v1 format).
- **The C emitter encodes JER**, not only the parser. `bcir_emit.c` writes X.697 text, so JER
  runs natively in both directions.

**The inventory itself is the first thing to fix (PORT-0, §5).** It should read `runtime/cpp/`
and `mlir/lib/` beside `runtime/c/`. The C units that mirror a module without naming it should
name it.

## 3. The components that should be native and are not

### Tier 1 — a native path already needs them

| # | Component (oracle) | Lines | Why native | Language, and why | Slot |
|---|---|---|---|---|---|
| N1 | **MC1 disassembly and listing**: `abi.streampack_tool`, `abi.artifact_tool` | 616 | The master roadmap's backend rail lists "a freestanding C twin for MC1 disassembly" as its first open step (§4.2). The C readers it would sit on exist: `bcir_sp_*` and the BCAB view. | **C**, freestanding: the readers are, and a listing over a borrowed view needs no heap | PORT-1; rides between phase slices |
| N2 | **Tokenizers**: `frontends.models.tokenizer` (byte-level BPE), `frontends.models.spm` (SentencePiece) | 511 | Native inference takes token ids only (`bcir_llama_cli --prompt-ids`). The Q8 model header records the tokenizer's SHA-256 but carries no tokenizer, so a standalone C deployment cannot read text. | **C**, hosted-allocator class; table-driven, bounded, fuzzed at the trust boundary | PORT-2; precedes SLM-1's `byte_bpe.v2` and the AI system's fused text pipeline (AL3) |
| N3 | **ECN's executable codecs**: the nine `asn1.ecn*` modules | 12,157 | No C encoder or decoder exists for an ECN-defined encoding. R25 checks ECN's legality on the law rail, but nothing executes it natively. The interface phase's packet codecs (IF-24) are ECN modules. | **C, generated** by `cgen` rather than hand-ported. The generator stays Python; its output is C. | IF-5 gains the ECN backend (this audit adds it to the interface roadmap). **Landed 2026-12-05**: `bcir/asn1/cgen_ecn.py` compiles an encoding object set to C -- one function per object the PDU's class reaches, its structure as control flow and its properties as constants -- over the freestanding runtime `runtime/c/bcir_ecn.c` (the oracle's `BitWriter`, value model, clause 24's transforms and leaf encoders); the octets and the refusals are `ecn_user.encode_with_user`'s over every encoding the ECN suite pins, `BCIR-FrameHeader.ecn` among them, and generated ones. The oracle had no ECN decoder then (`ecn_user` only writes), so there was no decoder to port. **2027-01-01**: X.692 has a codec made of its text since (`ecn_codec.py` over `ecn_plan.py`), and its plan is compiled too: `bcir/asn1/cgen_ecn_codec.py` writes constant tables, and `runtime/c/bcir_ecn_codec.c` encodes and decodes by them, freestanding, without allocation or recursion, with the oracle's answers. N3 is complete |
| N4 | **The event transducer**: `etl.fsm`, `etl.parse`, `etl.events` | 381 | Driver-packet ingestion (GEM-E, M5). C has `bcir_binrec.c` for binary records but no executable transducer or grammar-to-claims parser; MLIR has only the ops. | **C**, freestanding: fixed-state machines over bounded input | PORT-4, **landed 2026-11-20**: `bcir_etl.c`, freestanding, behind `bcir-etl` |

**The C verifier's law surface** is a fifth Tier-1 item, scoped rather than a module.
`bcir_verify.c` is declared over the C front end's subset and covers its laws:
- R1–R18, where R14–R17 are vacuous for scalar integer code;
- R19 and R20 (synchronous timing, clock-domain crossing), over the timing a
  `[[bcir::timing(...)]]` statement gives its claims (**PORT-3, landed 2026-11-20**);
- R21, advisory.

R19/R20 had run on the oracle and the law rail only, over a claim's optional timing, which no C
front end could give one. They mattered as soon as driver code with timing claims is compiled
by `bcir-cc` without the oracle (driver row 1, the event timers), so PORT-3 gave the C front
end a source form for them. A C23 attribute `[[bcir::timing(field = value, ...)]]` leads a
statement on both rails, and every claim the statement lowers carries the model's `Timing`;
`__has_c_attribute(bcir::timing)` is 1 on both, so a unit Clang builds too guards it. The
cross-rail canon holds each claim's timing, and `bcir_verify_unit` refuses a unit that breaks
either law, in the oracle's words (`bcir_verify_timing` lists every diagnostic). The C subset
audit's §4.5 records the slice. R22–R25 join the C path when tensor programs or generated
ASN.1 codecs do (IF-6).

### Tier 2 — the C++ toolchain (the migration proposal's CXX ladder)

These are planning-time, hosted and graph-heavy. The runtime consumes their output as data, the
way the native trainer runs PX-3's choices and PX-4's placement. They do not block a native
artifact; they remove Python from the offline toolchain.

| # | Component (oracle) | Lines | CXX slice | Notes |
|---|---|---|---|---|
| N5 | **The GEM+ solver portfolio**:<br>• `gem.exact`, `gem.dispatch`, `gem.diff`;<br>• `kbcir.csp`, `kbcir.joint`;<br>• `kbcir.regions`, `kbcir.dataflow`, `kbcir.expectation`, `kbcir.io_bounds`, `kbcir.objectives`, `kbcir.scope`;<br>• `kbcir.static_memory`, `kbcir.movement` | 8,334 | CXX2, CXX3 | One C++23 library with a C ABI façade in the planner ABI's style: records in, a plan and a certificate out. G12's work-unit budgets carry over unchanged. |
| N6 | **The incremental engine**: `kbcir.delta`, `gem.delta_chain`, `gem.delta_pack`, `verify.delta` | 1,797 | CXX4 | `PARITY.md` declares it oracle-only today: its outputs are the full chain's, which have native twins. A native engine is for re-planning cost at scale. **PORT-7, STOP (2026-11-21)**: [the GO/STOP](BCIR_N6_INCREMENTAL_ENGINE_GO_STOP_2026-11-21.md) -- the C planner re-plans from scratch at about 0.32 µs a claim (10.5 ms at 32,768), hosted re-planning already has the oracle's incremental chain (2.1 ms a delta there), no native consumer re-plans from declared deltas, and the DP already has three spellings; three conditions reopen it |
| N7 | **The ASN.1 host compiler**: `frontends.asn1` (lexer, parser, AST, lowering, printer) | 4,438 | CXX5 | The A/B audit times `compile_module` (`asn1_compile`) and has no native row. Port only after IF-1 and IF-2 settle the front end; porting a front end that still refuses three constructs would port the refusals. Both landed 2026-12-04, and so did PORT-9's first slice: the lexer, parser and printer in C++ (`runtime/cpp/bcir_asn1_front.cpp`). Its second, **2026-12-05**, is the lowering and IF-1's census (`runtime/cpp/bcir_asn1_lower.cpp`): every census row and every compiled module's type inventory the oracle's. N7 is complete. |
| N8 | **Native kernel lowering**: `lower.llvm`, `lower.alias_facts`, `lower.poison`, with `verify.alias` and `verify.poison` | 1,495 | — | `PARITY.md`: "the law rail emits no LLVM kernel". `-convert-bcir-to-llvm` covers only the machine edge (inline assembly, MMIO, atomics, interrupt frames). A BCIR-to-LLVM-dialect lowering in the MLIR rail is the native path, and the JIT microkernel's small runtime codegen slices (driver roadmap §7.5) need it. The Python emitters (`c_kernel`, `wasm`, `jvm_class`) stay as generators and oracles. Behind a written GO/STOP. |
| N9 | **The memory fabric**: `kbcir.ham`, `kbcir.context_shard`, `kbcir.optimization_memory` | 2,289 | CXX6 | Physical HAM is gated on driver evidence (HMF-D0–D5); the planning half can move earlier. **PORT-8's first slice landed 2026-11-21**: the optimization memory's hard-fact admission in C (`bcir_ai_facts_admit` beside `bcir_ai_q15_topk`), measured as 2.40 of the native query's 2.50 ms at 4,096 patterns before and the query 0.156 ms after. HAM's route planning (`kbcir.ham`) stays the oracle's until a native producer of its attested `HardwareEnvelope` exists (HMF-D0), as the master roadmap's item 6 keeps native HAM behind the driver evidence. **PORT-8's second slice landed 2026-12-01**: context-shard activation (`kbcir.context_shard`), the AI system's services' hosted manifest work, as `runtime/cpp/bcir_context_shard.cpp` behind `bcir_context_shard.h` -- the manifest, catalog and activation read as `from_json` reads them, their canonical JSON and digests, `resolve`, `certify_context_activation` and `verify_context_payload`, every answer the oracle's over a generated corpus (`test_cpp_context_shard.py`). What is left of N9 is HAM, gated on HMF-D0 |

### Tier 3 — gated on a consumer that does not exist yet

| # | Component (oracle) | Lines | Language | Its consumer |
|---|---|---|---|---|
| N10 | `frontends.models.paged_kv`, `frontends.models.serve` | 1,123 | C | Native serving. Production serving is open in the master roadmap; `bcir_llama.c` already runs greedy generation. **The control plane landed 2026-11-21**: `bcir_serve.c`, freestanding -- `PagedKV`'s page table (each page admitted by `bcir_dma_admit`, the capacity law, `data_gen` and `map_gen`, eviction) and the token schema (`check_token_dfa`, the constrained step and its deadlock); the session modules, certificates and manifests stay the oracle's. **The session landed 2026-12-03**: `bcir_session_input` writes `decode_session_module`'s module as the BKPI record `encode_input` writes for it, byte for byte (both prefill arms, the measured entries the session reads), and `bcir_session_certify` is `certify_session`, both arms planned by `bcir_kplan.c` -- the C rail's only module, so a general Module encoder has no C caller. **Still the oracle's**: a generation's R13 manifest is `generate()`'s, which drives the Python decoder |
| N11 | `kbcir.device_manifest` | 534 | C | A JIT-microkernel instance binding device manifests at instantiation (driver roadmap §7.5). Today drivers read generated headers (`uart16550_regs.h`). **Landed 2026-11-21**: `bcir_devman.c`, freestanding -- `load_device_manifest` over the one bounded JSON reader both rails now share, the digest re-derived over the oracle's canonical JSON, `check_device_manifest`, the bank table `bcir_dma_admit` takes and `probe_agree`'s veto. **Its remainder landed 2026-12-01**: `move_cost` and `move_claim`'s op and domain (`bcir_devman_move_cost`, `bcir_devman_move_op`) and `check_bank_moves` over the planner's own record (`bcir_kp_check_bank_moves`). N11 is complete |
| N12 | `kbcir.dma`, `kbcir.events` | 397 | C | Driver row 2, DMA and the ownership engine, and its blueprint. **Run-time half landed 2026-11-21**: `bcir_dma.c`, freestanding -- `check_strided_view`'s admission and `dma_descriptors`' ring; the pricing, the transfer module and `kbcir.events`' laws stay the oracle's and the law rail's. **The pricing landed 2026-12-01**: `dma_cost` as `bcir_devman_dma_cost`. The transfer module (a builder of oracle modules) and the event laws EV1–EV3 stay the oracle's and the law rail's (`BCIRVerifyPass.cpp`): no native record carries an event phase, and adding one is an ABI change with no consumer yet |
| N13 | `telemetry_export` (Prometheus, OTLP and Redfish-shaped adapters) | 910 | C or C++ | A native telemetry or ledger service (the AI system's ledger role). **The Prometheus exposition landed 2026-11-21**: `bcir_prom.c`, freestanding -- `to_prometheus`'s text octet for octet for integer-valued snapshots, the witness and the sensitivity ranking; float series (Python's shortest `repr`), the T3 derived metrics, the OTLP push and the Redfish report stay the oracle's hosted adapters. **The rest landed 2026-12-01**, freestanding in `bcir_prom.c`: `repr(float)` (`bcir_prom_float`, Burger and Dybvig's shortest digits over exact integers, dtoa's half-even tie), float series and sensitivity rows, the T3 derived gauges and `derive_field_metrics` itself (`bcir_prom_derive`, a correctly rounded quotient and root), the OTLP push payload (`bcir_prom_otlp`) and the Redfish MetricReport (`bcir_prom_redfish`). `parse_redfish_metric_report` stayed the oracle's: it read values with Python's `int()` and `float()`, a grammar no native reader should copy. **That landed 2026-12-05**, the grammar first: the oracle now reads a `MetricValue` string by ECMA-404's number grammar between JSON white space and reads the report through the bounded reader both rails share (`jer_bounded.scan` under `REDFISH_LIMITS`), and `bcir_prom_redfish_read` (`runtime/c/bcir_redfish.c`, freestanding, over `bcir_jer`) is its twin -- every reading, kept or skipped, and every refusal the oracle's, each double bit for bit (a correctly rounded decimal reading over exact integers, no libc). N13 is complete |
| N14 | `kbcir.rcsp` (budgeted selection under live Θ) | 206 | C | On-target re-planning under a budget. `-bcir-rcsp` holds the law. **The budgeted planner landed 2026-11-21**: `bcir_kp_plan_budgeted` in `bcir_kplan.c`, `optimize_constrained`'s label DP over the C planner's own offer, the caps the caller's argument (BKPI is unchanged), `BCIR_ERR_INFEASIBLE` appended; 2,500 plans == the oracle's BKPR octet for octet or infeasible at its claim, the labels kept the oracle's. `pareto_plans` stays the oracle's. **`pareto_plans` landed 2026-12-01** as `bcir_kp_pareto`, plan for plan over the planner corpus. N14 is complete |

### What stays in Python

The remainder, by the placement rule's own list:
- executable semantics and readable legality oracles (`verify`, `model`, the `asn1` schema model);
- research architectures and the ML-breadth references (`kbcir.transformer`, `recurrent`,
  `byte_latent`, `adaptive_transformer`);
- learned priors and calibration (`tile_prior`, `channel_prior`, `bayescal`, `calibrate`,
  `calibloop`, `moegate`);
- hosted training (`bcir.hosted`);
- test and fuzz generators (`kbcir.differential`, `kbcir.fuzz`, `verify.structural_corpus`);
- analysis and reports (`performance_audit`, `telemetry_replay`, `bench`);
- host tooling (`toolchain`, `run`, `bcir.make`'s runner);
- every code generator whose output is C or another target, including `asn1.cgen` and the
  `lower` emitters.

The migration proposal is explicit that these are not to be moved "merely to increase C++ line
count".

## 4. C or C++ for K_BCIR, and whether to grow C++

### 4.1 Where K_BCIR runs today

| Realization | What it is | Role |
|---|---|---|
| `bcir/kbcir` (Python) | the cost algebra, the realization optimizer, RCSP and the whole GEM+ portfolio | the oracle |
| `bcir_kplan.c` (C, 1,623 lines) | the compact planner (G17): canonical phase order, the fused offer with CSE and deforestation discounts, the coupled min-plus path, exact 128-bit arithmetic, the measured-price table (PX-3b-2) and the hydrate to a StreamPack | the native core, freestanding, byte-identical to the oracle (`planner.parity`, `hydrate.native.parity`) |
| `mlir/lib/passes` (C++23) | the cost model, plan, RCSP and Pareto, scheduling, overlap and the operator costs as `bcir-opt` passes | the law rail: an independent third implementation the other two must agree with |

### 4.2 The deciding facts

- **Where the code runs decides the language.** On a target, a driver or a microkernel, or in
  a re-plan at a quiescent boundary, the planner has no allocator, no libc and no unwinder. C
  is the only option, and it exists. Offline, in the toolchain, the planner may allocate freely
  but must be correct over large, growing graphs.
- **The offline solvers are container code.** Branch and bound, the CSP rail's propagation,
  e-graph saturation, region trees, the static planner's portfolio and the delta's dependency
  cones each need dynamic graphs, hash maps, priority queues and memo tables. Freestanding C
  would rebuild each of those per solver. This repository's own record is that the defects live
  in that code: the security laws' L3 (bounds where the resource commits) and L14 (one
  predicate, not five local repairs) came from it.
- **C++23 keeps the memory control that matters.**
  - Allocation goes through an injected `std::pmr::memory_resource`, the C++ spelling of the
    C rail's injected `bcir_host_allocator`. An arena per solve gives one release point, and a
    failing resource drives the same allocation-failure campaign the C rail runs.
  - `std::expected` carries refusals as values with the C rail's status vocabulary, so control
    flow stays explicit and no exception crosses the C ABI.
  - RAII makes idempotent teardown a property of the types, where C has to test it, and move-only
    owners make a lifetime a type error. The seam's `PackOwner`/`Borrow` already does this.
  - What C++ costs, and how each is kept out: hidden allocation (`pmr` containers only, no
    `std::function` in hot loops), global constructors (none), template bloat (explicit
    instantiation), RTTI and exceptions (off at the façade).
- **Independence is kept by checking, not by duplicating search.** The boundary says C++
  "never computes a verdict"; the solver proposes and does not decide. A C++ solver's plan is
  accepted only after the C verifier (R9 over the plan, R10/R11 over the pack) and the law rail
  re-derive it, and those share no code with the solver. Its optimality certificate is checked
  against its own stated bound by the existing certificate checks. It is the same arrangement
  as "learning proposes; certificates dispose" (master invariant 3), applied to search.
- **One native realization per component.** A solver library must not become a fourth copy of
  an algorithm that already has a C twin and an MLIR pass. The core planner stays C only. The
  C++ library takes only what has no native form today: Tier 2's N5–N9. The MLIR passes stay
  the independent law and do not link the library, or the law rail would share bugs with the
  thing it checks.

### 4.3 Why the C++ rail stayed thin, and why that changes now

The build went bottom-up:
- frozen ABIs, codecs, kernels, the runtime, the C front end and drivers, all of them C's
  territory;
- a C++ seam held to the one thing C lacks, dynamic and distributed orchestration.

That was correct for what was built. The work now queued is C++'s territory by the placement
rule:
- the interface phase's ASN.1 host compiler (N7);
- the GEM+ portfolio leaving Python (N5, N6);
- the memory fabric's planning (N9);
- a native kernel lowering (N8).

Keeping that work in Python keeps Python in the toolchain. Writing it in freestanding C builds
containers by hand for code that never runs on a target.

### 4.4 The rules for growing C++

1. **C++ stays hosted.** Nothing freestanding, nothing in a driver, nothing on the
   deterministic artifact path. The C units do not move.
2. **One library, a C ABI façade.** Records in and records out, in the planner ABI's style
   (BKPI/BKPR), so a C or Python caller never sees a C++ type. It is standalone like the seam,
   not part of the MLIR cmake, and built by BCIR Make and CMake from `runtime/manifest.json`.
3. **Arena memory and value errors**: `pmr` only, `std::expected` at every fallible call, no
   exception across the façade, no global state. A standard pool resource is not a given: PORT-5's
   allocation campaign found libstdc++'s `unsynchronized_pool_resource` (13 through 16) broken by a
   refused upstream allocation, so the library's arena (`phase_arena`) is its own.
4. **Parity before trust.** Each solver reproduces the oracle over a generated corpus before
   any certificate names it. It runs under ASan/UBSan, gets a fuzzer at the façade and joins
   the allocation-failure campaign, exactly as a C twin does.
5. **Its plans are checked, never trusted.** The C and MLIR verifiers decide them.
6. **C++23 on the CI floor.** The CI-default GCC 13 and Clang 18 cover C++23's `std::expected`
   and `pmr`, and the MLIR rail already builds as C++23. The seam's C++17 stays as it is.

## 5. The order

| Slice | What | When |
|---|---|---|
| **PORT-0** (**landed 2026-11-10**: 45 twinned modules became 66; C 47, C++ 1, MLIR 21) | The inventory reads `runtime/cpp/` and `mlir/lib/` and counts their twins. C units that mirror a module without naming it name it (`bcir_artifact_bundle.c`, `bcir_q4_kernel.c`). The A/B audit's Python-only rows show their MLIR pass where one exists. | First; small, tooling only |
| **PORT-1** (**landed 2026-11-10**: `bcir-pack` and `bcir-bundle` in C, the oracle's octets over 78 packs, 3 bundles, 34 envelopes and their resealed mutants; 66 twinned modules became 68) | N1, MC1 disassembly in C. The views the oracle delegates to a resident disassembler, and the ASN.1 projections, stay the Python tool's | Between interface-phase slices |
| **PORT-2** (**landed 2026-11-10**: `bcir_bpe.c` and `bcir_spm.c` behind `bcir-tokenize`. The byte-level BPE reads `tokenizer.json` through the bounded JSON reader both rails now share; SentencePiece reads `tokenizer.model`'s wire format. Both give the oracle's verdicts, ids and octets. 68 twinned modules became 70) | N2, the tokenizers in C | Between slices; before SLM-1 |
| **PORT-3** (**landed 2026-11-20**: R19/R20 in `bcir_verify.c`, the oracle's words for every diagnostic; `[[bcir::timing(...)]]` gives a statement's claims their timing on both C front ends, the canon holding it; a vendor's `[[...]]` attribute, which both rails had dropped, refused alike unless it is a known hint) | The C verifier's R19/R20 | With driver row 1 |
| **PORT-4** (**landed 2026-11-20**: `bcir_etl.c` -- the transducer, the event descriptors and the mini-ROP grammar, freestanding, every output in a buffer the caller sized -- behind `bcir-etl`, every verdict the oracle's over 601 programs, 312 machines and 300 descriptors; the oracle's parser now refuses with a verdict where it had raised `KeyError`, taken a count past 64 bits or let a second statement replace the first; 70 twinned modules became 73) | N4, the event transducer in C | With the UART event-driven slices |
| ECN in `cgen` (**landed 2026-12-05** as an encoder alone, `cgen_ecn.py` over `runtime/c/bcir_ecn.c`, held to the rail that wrote only; both were retired with that rail on 2027-01-02; **2027-01-01**: `cgen_ecn_codec.py` over `runtime/c/bcir_ecn_codec.c`, encoder and decoder, held to `ecn_codec`) | N3 | Inside the interface phase, IF-5 |
| **PORT-5** (**landed 2026-11-20**: `runtime/cpp/bcir_exact.cpp` behind `bcir_exact.h`, C++23 -- the façade, one arena per phase over the caller's allocator, failures as values -- with `exact_schedule`'s search expansion for expansion over 7,430 runs; libstdc++'s pool resource failed the allocation campaign, so the arena is the library's own) | The C++ solver library's foundation: the façade, the arena and error conventions, and the first solver (`gem.exact`) at parity | After the interface phase's stage A |
| **PORT-6 to PORT-9** (PORT-6's first slice **landed 2026-11-21**: `kbcir.csp`, the exact finite-domain solver, as `runtime/cpp/bcir_csp.cpp` behind `bcir_csp.h`, node for node over 1,308 runs; its second **2026-11-29**: `gem.diff`, the plan and certificate diff, as `runtime/cpp/bcir_diff.cpp` behind `bcir_diff.h`, the oracle's text over 1,636 pairs; its third the same day: `kbcir.io_bounds`, the pebble I/O bound, its exact optimum and the hierarchical roofline, as `runtime/cpp/bcir_io_bounds.cpp` behind `bcir_io_bounds.h`, the oracle's text over 3,330 cases; its fourth: `kbcir.dataflow`, the SDF and timed-event models, as `runtime/cpp/bcir_dataflow.cpp` behind `bcir_dataflow.h`, the oracle's text over 2,108 cases, critical cycles node for node; its fifth: `kbcir.expectation`, a Markov program's exact expected cost, as `runtime/cpp/bcir_expectation.cpp` behind `bcir_expectation.h`, the oracle's text over 1,828 cases; its sixth: `gem.dispatch`'s law, the choice of solver and the value of optimization, as `runtime/cpp/bcir_dispatch.cpp` behind `bcir_dispatch.h`, the oracle's decisions, reasons included, over 40,895 cases (its runners wait on the solvers they call: static memory and the selection); its seventh: `kbcir.static_memory`'s layouts -- the alignment-aware bound, first fit, the best-fit portfolio and the bounded exact search with its resumable state -- as `runtime/cpp/bcir_static_memory.cpp` behind `bcir_static_memory.h`, the oracle's layouts offset for offset over 12,340 cases, the search state frame for frame; its eighth: `kbcir.joint`, G28's region -- the parent's pipeline and the joint optimum, composed from the library's own static memory and finite-domain solver -- as `runtime/cpp/bcir_joint.cpp` behind `bcir_joint.h`, every start, offset, bound and node the oracle's over 1,066 cases; its ninth: `kbcir.objectives`, G6 and G22's typed objective registry -- the seven entries under both overflow policies, the laws `verify_objective` checks and the two relaxations over a layered DAG -- as `runtime/cpp/bcir_objectives.cpp` behind `bcir_objectives.h`, every answer the oracle's over 10,246 cases; its tenth: `kbcir.scope`, G0's `ExecutionScopeV1` -- the canonical octets a certificate's identity is digested from, the scope's digest and its components', `diff`, the TMSAO class ladder and the gap -- as `runtime/cpp/bcir_scope.cpp` behind `bcir_scope.h`, over the runtime's one SHA-256, every answer the oracle's over 16,964 cases, the 72 scopes the planner's certificates bind to among them, once the oracle's canonical form was made the written form (its set order had followed `repr`, so one scope had three digests across processes); its eleventh: `kbcir.regions`, G6's typed regions with their G23, G24 and G30 kinds and the depth-two nest model they read (`kbcir.polyhedral`) -- recognition, the verifier and the floors over the planner's own offer -- as `runtime/cpp/bcir_regions.cpp` behind `bcir_regions.h`, its dataflow regions the library's own dataflow solver's, every answer the oracle's over 7,424 cases; its twelfth and last: `kbcir.movement`, G8's data movement as a checked transformation -- the route, the spec's digest, the single pass that builds M′ with the capacity loop's Belady evictions, the laws MV1–MV11 and the planner's exact and greedy search over the oracle's own prices -- as `runtime/cpp/bcir_movement.cpp` behind `bcir_movement.h`, every answer the oracle's over 23,922 cases, once the ten oracle defects the port found were fixed on both rails. N5 is complete. PORT-7, N6's incremental engine, is **STOP** ([the GO/STOP](BCIR_N6_INCREMENTAL_ENGINE_GO_STOP_2026-11-21.md), measured: the C planner's whole re-plan is 10.5 ms at 32,768 claims and no native consumer re-plans from deltas). PORT-8, N9's planning half, **landed its first slice 2026-11-21**: the optimization memory's hard-fact admission in C beside its Q15 top-k, the native query 16 times faster at 4,096 patterns; HAM's route planning waits on a native `HardwareEnvelope` producer (HMF-D0); its second, **2026-12-01**: context-shard activation in the hosted C++ library (`bcir_context_shard.cpp`), so all of N9 but HAM is native. PORT-9, N7, waits on IF-1 and IF-2, as N7's row says: IF-1's corpus of public protocol modules, each license-reviewed and vendored or fetched by pinned digest, **landed 2026-12-04** (`bcir/frontends/asn1/testdata/corpus/`), and IF-2 closed the refusals its census found the same day, so PORT-9 is unblocked. Its first slice **landed 2026-12-04**: the front end's lexer, parser and printer as `runtime/cpp/bcir_asn1_front.cpp` behind `bcir_asn1_front.h`, `print_module(parse_module(...))` octet for octet and every refusal in the oracle's words at its position, over 8,741 cases (IF-1's corpus and the repository's modules, named constructs, generated modules, their token mutants and character-level texts). That holds once the fourteen oracle defects the port found were fixed on both rails: X.680's digits, letters and white space read by Unicode's predicates, three printed forms that dropped or misplaced text, six places where the printed module re-read as another module or not at all, and a skipped element that ran past a value set's brace. Its second **landed 2026-12-05**: the lowering onto the schema model and IF-1's census as `runtime/cpp/bcir_asn1_lower.cpp` behind `bcir_asn1_lower.h` -- each module compiled against what it imports, a group that imports one another lowered together, and one row per module, its type count and inventory digest or its refusal in the oracle's words -- every row and every compiled module's inventory line the oracle's over the corpus censused whole, the repository's modules, named constructs, generated modules and module sets and their mutants, once the eight oracle defects the port found were fixed on both rails: four definitions the lowering followed without end (a dummy governed by itself, COMPONENTS OF inside its own component, a selection type selecting itself, a type that is only a reference to itself), a schema refusal met while lowering read as a crash, an object identifier component that took any value whose items `int()` accepts, a value range bounded by a string outside a permitted alphabet that crashed, and a value set actual the model cannot narrow read differently in its own module and another. N7 is complete) | the incremental engine (N6, CXX4), the memory fabric's planning (N9, CXX6) and N7, the ASN.1 host compiler (CXX5) | Alternating with the foundation and driver work |
| **PORT-10** (**STOP, 2026-11-21**: [the GO/STOP](BCIR_N8_NATIVE_LOWERING_GO_STOP_2026-11-21.md) -- the lowering is one claim wide, the C backend is already a second path to LLVM held to one alias-fact set, and no scheduled slice generates code at run time; three conditions reopen it) | N8, a native kernel lowering in MLIR | Behind a GO/STOP written after PORT-5 |
| Tier 3 (**landed 2026-11-21, what needs no hardware**: N10's control plane, `bcir_serve.c`; N11, `bcir_devman.c`; N12's run-time half, `bcir_dma.c`; N13's Prometheus exposition, `bcir_prom.c`; N14's budgeted planner in `bcir_kplan.c`. **2026-12-01**: N11 and N14 complete (the move pricing, `check_bank_moves`, `pareto_plans`); N12's pricing; N13 but the Redfish reader (floats, T3, OTLP, the Redfish report). **2026-12-03**: N10's session record and certificate. Left: N10's generation manifest (it is `generate()`'s, which drives the Python decoder), N12's transfer module and event laws (no native record carries an event phase), the Redfish reader (Python's number grammar)) | N10–N14 | Each with its consumer |

The C half of this placement, the verified subset the runtime's C could be compiled by, is
audited in [`BCIR_C_SUBSET_AUDIT_2026-11-10.md`](BCIR_C_SUBSET_AUDIT_2026-11-10.md). That audit
adds three subsystems to this list: a deterministic counter-based RNG, a native data loader, and
hardware digests.

## 6. Threats to this audit

- **A reference is not a twin.** A native file naming a module can be a comment. Every Tier-1
  and Tier-2 row was checked in the code. The two counts in §2 (48 MLIR counterparts, 16
  package-level twins) are references, labeled as such.
- **Module granularity hides partial twins.** A module with a twin can still have functions
  without one. This audit names partial coverage only where it was checked: the C verifier's
  laws, BCAB's writer (which stays Python, build-time) and JER (complete in both directions).
- **Line counts measure size, not effort.** A port's cost is its parity corpus and gates as
  much as its code.
