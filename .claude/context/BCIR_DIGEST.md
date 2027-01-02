# BCIR repo digest (compressed knowledge base — read this INSTEAD of exploring)

<!-- KNOWLEDGE:BEGIN -->
## Start here: the next build phase (2026-11-08, `main` after #825)

**Where things stand.** UART U0–U2 have landed (#823, U0 on every rail). CI runs once per change;
its CMake cells took 12–19 min in the last runs, against 28–48 before (#825).

**The phase now open is the interface phase** (`docs/BCIR_INTERFACE_PHASE_ROADMAP.md`, master
§3.4), by the owner's direction: finish the compiler backend before the database, Unicode and
laboratory work. It runs IF-1–IF-25 in six stages:
- A: the ASN.1 compiler (grammar corpus and the refusals it found -- both landed -- then random
  values, `cgen` to production, tooling);
- B: qualification against independent comparators;
- C: the minimal compiled JSON investigation;
- D: notations and formats (ABNF, CSN.1, XDR, CBOR, Protobuf, XML, SDXF, MessagePack);
- E: cryptographic standards (providers, PKIX, CMS/PKCS, S/MIME, TLS 1.3);
- F: networking over hosted transports.

**IF-1 and IF-2 have landed; the next slice is IF-3**, schema-driven random values. ASN.1's
encoding rules and ECN are complete, and the front end compiles 45 of the 62 real-world modules of
IF-1's corpus (the rest stop on withdrawn X.208 notation, RFC source defects, or ITU-T modules no
reachable source carries). What the phase finishes:
- the study-scale `cgen`, which has only canonical OER, unaligned PER and the ITS binary rule;
- every peer format, every cryptographic standard beyond SHA-256, HMAC and Ed25519, and every
  network protocol.

Unicode-dependent pieces go ASCII-first with declared refusals.

**Native ports** (`docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md`). 54 oracle modules
(about 35K lines) should gain a native form:
- Tier 1, a native path needs them: MC1 disassembly, the tokenizers, the event transducer, and
  ECN codecs through `cgen`.
- Tier 2, the C++ toolchain: the GEM+ solvers, the incremental engine, the ASN.1 host compiler,
  kernel lowering and the memory fabric.
- Tier 3, consumer-gated.

The language rule:
- On-target code is C. `bcir_kplan.c` is already the native K_BCIR core.
- The hosted toolchain is one C++23 library behind a C ABI façade, re-checked by the
  verifiers.

PORT-0 landed: the oracle inventory reads all three rails (C, the C++ seam, the MLIR passes by
path only), so 66 modules show a twin where 45 did.

**The verified C subset against the runtime** (`docs/research/BCIR_C_SUBSET_AUDIT_2026-11-10.md`):
- `bcir-cfront` parses 6 of 33 runtime units and compiles 10 once CSUB-1 lands (multi-line
  macro calls, file-scope `static_assert`, the standard headers' macros).
- CSUB-2 to CSUB-6 add table idioms, `<stdbit.h>`/`<stdckdint.h>`, `<stdatomic.h>` calls, a
  hosted profile and AI numerics.
- R18 stays: `bcir_per.c`'s one-level recursion gets fixed instead.
- Subsystems needed now: a counter-based RNG, a native data loader, hardware digests.

The offline **foundation phase** runs alongside #838 under
`docs/BCIR_MASTER_ROADMAP.md` §3.1–3.2 and §11.

| Program | Landed | Before the drivers resume |
|---|---|---|
| Hybrid database (`training/DATABASE_ROADMAP.md`) | S1–S19, P1–P4, source registry, exact Q15 lookup and offline fact and passage retrieval | Follow the joint tracker for generation and service work |
| Unicode 17.0 (`training/UNICODE_ROADMAP.md`) | UC-8b frozen at 2,285 rows. UC-9 through Lao has 6,457 rows and twenty-two profiles including UC-8b. AIS-1 binds evidence, AIS-2 executes Q15 lookups and AIS-3 shares scans and caches handles. AIS-4 joins typed keys | Pair Tibetan with AIS-5, then Hangul and optimization trials before UC-10–11 |
| SLM laboratory (`training/SLM_ROADMAP.md`) | Hosted SLM-1–7, paired reader replay and passage tests | Keep four-layer GQA for recall. SLM-8–13 remain deferred |

**SLM-1 can run independently** with UC-8b frozen after #850. The source
registry precedes SLM-2. Update the delivery tracker on every database build. See `docs/research/BCIR_UNICODE_NATIVE_UC8.md`
for the build, checks and measurement limits. The live handoff is in
`docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md` §3. One commit per requested slice on
this PR, RED before GREEN, under the one-way corpus law (`AGENTS.md`).

After the foundation and interface phases, the driver order resumes (`docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md` §5.6:
timers, DMA, virtio first, on a schedule), alternating one slice at a time with deferred SLM work. A measured bottleneck goes to the layer that owns it (master §3.2):
in-process memory pressure is user-space work; device transfers, datasets past the page cache,
page and NUMA policy, inter-process copies, jitter and missing counters are driver and kernel work.

**Proposed, after IF-4 to IF-6: the language and systems programs**
(`docs/BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md`, 2026-12-11; design only, no slice landed). Seven
programs: BCIR-PTS program transformation (PTS-n, Program Model P=(N,E,T,S,A,C,Ω), candidate laws
PTL1–PTL17, which are not R-laws), BCIR-RFL reflection (RFL-n over domains RFL-L0–L5), network
layers NL0–NL8 (renamed from the design's N0–N8, which collide with the native port audit's rows)
with NET-0–17, federated memory (FMEM-n), the virtual environment and sandbox profiles (VENV-n), and
the benchmark program with a format coverage matrix (BENCH-n, extending IF-8/IF-9/SI-06). Its §6
order is a suggestion the owner has not accepted.

**The three programs are one system** (`docs/BCIR_AI_SYSTEM_ROADMAP.md`, master §3.3; design, no
slice landed). It has:
- one knowledge epoch binding every generation a result read, declared in `ExecutionScopeV1`'s `G`;
- one planner and artifact path (K_BCIR → GEM+ → StreamPack) for lookups, text and training alike;
- eight service roles on the IPC primitives, with control records on SPSC rings, read-only
  generation mappings and leased buffers.

Its AIS-1–AIS-9 follow the foundation exit and alternate with the drivers. Build UC-n and SLM-n so
the system can use them: state lives in generations and digests.

UC-1's default verification is offline. For an independent refetch, use the commands in
`training/UNICODE_LANGREF.md` on a host with access to `www.unicode.org`.

The host is 4 vCPUs, 16 GB, no GPU and no PMU. Work at two workers with heavy gates serialized, and
run `python3 tools/local/latest_toolchain.py status` before a PR.

## Curated knowledge (current through PR #749 and package 0.2.0, 2026-09-03)

**What BCIR is.** A registry-first, phase-ordered, lane-typed, cost-governed
correspondence IR: `K_BCIR(G|H,Θ) = min_π M(π,Θ) s.t. R(π,Θ) ⪯
B(H,Θ)`. It selects a legal realization under a 12-dimensional integer/Q8 cost
vector, live pressure Θ, and RCSP budgets. BCIR is a planning, verification, artifact,
and runtime layer above resident LLVM/GCC/vendor toolchains; it is not a replacement
instruction selector by default.

**Implementation rails.**
- `bcir/` is the dependency-free Python conformance oracle: R1–R25 semantics,
  K_BCIR planning/certified learned organs, GEM scheduling and StreamPack v1–v4,
  frontends/ETL, telemetry, model/training references, BCIRQ8, hosted lowering, and the
  ASN.1 portfolio (`bcir/asn1/`): X.680–X.683 schema rail, DER-out/BER-in X.690, PER,
  OER, XER, JER (bounded J1 oracle + schema-plan compiler), complete X.692 ECN, and
  cost-governed encoding selection with calibrated/certified native tables.
  Python LLVM AOT/JIT accepts exactly one supported elementwise claim; arbitrary graphs
  are rejected rather than truncated.
- `mlir/` is the ODS/TableGen/C++ law rail: verifier and optimizer passes, partial AOT
  preparation, IRDL projection, typed x86 entry/descriptor/segment/ordinary-interrupt
  edges, and the `bcir.asn1.*` (R24) / `bcir.ecn.*` (R25) schema-legality dialects.
  `bcir-aot` may intentionally leave residual BCIR/GEM operations. Targets LLVM 23 (22 still in the CI matrix).
- `runtime/c/` contains three enforced classes: heap-free freestanding code; hosted
  compiler/model tools with allocator injection and fail-every-allocation tests; and
  driver adapters using handles/offsets rather than cross-boundary pointers. It includes
  the C-front/compiler rail, RuntimeChannel v1 loopback, StreamPack/telemetry codecs,
  standalone BCIRQ8 Llama inference, the allocation-free BCAB reader/selector, and
  freestanding ASN.1 twins (X.690, PER incl. the bit-oriented writer + plan-driven
  decoder, OER, XER, JER bounded reader) — every trust boundary fuzzed under
  ASan/UBSan. `runtime/cpp/` is a narrow orchestration seam (plus the J5 SIMD JER
  structural index) over the freestanding pack table (G16): artifacts cross as borrowed
  views admitted by the live control plane; single-node and dynamic-graph backends are
  real; the distributed partition and BSHM manifest-of-shards are real, and only its
  cross-node dispatch remains an explicit stub.
- `training/` is a standalone corpus for human, agent, and model training, one folder per
  subject; `training/llvm/` is the LLVM/MLIR/compiler subject, never a
  runtime dependency. Its aggregate CMake gate is bounded to two lit workers.

**Contracts and ownership.** `docs/BCIR_LANGREF.md` is normative and owns BCIRQ8 v1 and
the ASN.1/ECN law sections (§17; a 2026-08-11 direct commit also appended a large
"comprehensive system report" after §19). `docs/BCIR_ASN1_X690_ABI.md` owns the
DER/BER contract and the A1–A5 laws; `docs/BCIR_ASN1_BUILDOUT_ROADMAP.md` +
`docs/BCIR_ASN1_JSON_ROADMAP.md` own the ASN.1/JER phase ladders;
`docs/research/BCIR_GEMPLUS_ROADMAP.md` owns GEM+/TMSAO slices G0–G18 in six stages and the
exact/ratio/wall + TMSAO-1..4 measurement discipline; `docs/BCIR_TARGET_ACCESS.md`
records probed host-capability limits. `docs/BCIR_MASTER_ROADMAP.md` owns portfolio
order, not history. `docs/kernel/` owns driver/kernel/StreamPack/BCAB/telemetry
contracts; `docs/machine-learning/` owns model and ML programs; `docs/languages/` owns
language rails and C memory discipline; `docs/research/` holds
comparative/feasibility/security evidence. Counts live only in generated
`docs/STATUS.md`; chronology lives in `docs/DEVELOPMENT_HISTORY.md` and git. Docs carry
machine-checked claim markers (`test_docs_claims`).

**Landed versus open.** Typed x86 long-mode entry, descriptor/task/segment operations,
and an ordinary interrupt-frame trampoline are assemble-smoke-gated. RuntimeChannel v1,
event phases, DMA descriptors, frozen Q8 priors, telemetry registry/frame/metrics/export
serialization, and the pinned TinyLlama BCIRQ8→standalone-C parity gate are code-backed.
The ASN.1 portfolio is complete on its documented subsets with cost-governed encoding
selection (the build-out thesis executed: value + target + budget → certified legal wire
format); ECN's refusal list is empty; two calibration targets are admitted (Cortex-X4 +
Cortex-A520, same phone, deliberately per-core tables). GEM+ G0 (ExecutionScopeV1 scope
identity + TMSAO-1..4 ladder) landed; G9 landed (S5-A: one derivation of the declared alias
facts -- `noalias`, alias scopes from the RID partition, TBAA, `volatile`, a barrier's fences --
on every emitter of the elementwise kernel, R12-held, `docs/kernel/BCIR_ALIAS_FACTS.md`);
since G4 the proof rail issues TMSAO-1/TMSAO-2 certificates (the fast rail and virtualized
measurements stay TMSAO-4; TMSAO-3 is Stage 6, hardware-gated). All of the 2026-09-04
re-staging has landed -- GEM+ G1–G18 (plan ABI, dispatch law with work-unit budgets, workload
`W`, control-record ABI, live SPSC ring, data-plane hand-off, compact/native planner parity,
incremental re-verification) and its Stage 0 closure items S0-1…S0-10; what remains is the
2026-10-06 audit's completion ladder (`docs/research/BCIR_GEMPLUS_ROADMAP.md` §9, every slice
closed by a before/after `tools/perf/ab_audit.py` run) (landed, in order: S0-4/S0-7/S0-10 as S0-A, S0-3/S0-5/S0-9 as S0-B, S0-6 as S0-C, S0-1 as S0-D, and S0-2 as
S0-E — StreamPack v4's per-resource generation vector, R11 per resource on three rails; G7
as S0-F — the native rig's full-cycle walk, census, raw samples and attested tenancy; S0-8 as
S0-G — the LLVM kernel's runtime-n tail contract; Stage 0 is closed; Stage 1's G1 landed as
S1-A — one canonical schedule artifact `gem.schedule.schedule_plan` / `BCIRSchedule.h` read by
the price, both executors and the four law-rail passes, the hazard DAG (`hazard_predecessors`:
data hazards + barriered/volatile fences) built before the tail split, the CSE identity complete
and its exclusions categorical on both rails, `pricing.eft.divergence` 1.9922 → 1.0; G3 landed as
S1-B — `provenance.canonical_stream` / `module_identity` / `digest_of`: the module digest computed
once per `Module.revision` from one iterative walk, validated by content by any verifier and
recomputed at the trust boundaries, `static_memory.digests.2048` 3 → 1; G11 landed as S1-C —
`ExecutionPlanV1`, the plan as bytes: `gem.execution_plan` / `abi.execution_plan_abi` /
`runtime/c/bcir_execution_plan.h` / the `BCIR-ExecutionPlan` ASN.1 module / BCAB kind 25, the
pack bound to its plan by bytes on both rails, the four G11 rows at 0; G5 landed as S1-D —
`static_memory.schedule_intervals` / `plan_static_memory(schedule=, layout="exact")` /
`exact_layout`: schedule-aware liveness bound to the placement, the two-phase alias fixture
refused or given disjoint storage, the bounded exact layout with its lower bound, gap and stop
reason recomputed by the verifier, the alias law an exact sweep (`static_memory.verify.2048`
35 → 16 ms), ExecutionPlanV1 v2, the three `memory.*` rows at their bounds; Stage 1 is complete; G2 landed as S2-A — `gem.schedule.EftPlacer` / `_PhaseDispatch`:
the base placement recorded once, a trial replayed from a checkpoint with later phases skipped
unless they touch a moved rid, the sweep reading `optimize`'s candidate map and the placer's
artifact, identical assignment to the full re-placement reference on 1,344 cases,
`optimize_scheduled.slowdown.512` 6.4 → 3.5×, the general case 44.5 → 4.7×,
`sweep.replacement.fraction` 1.0 → 0.0625; G4 landed as S2-B — `gem.exact`: `exact_schedule` (bounded
branch-and-bound over active schedules, the heuristic as the seed, a valid L on a budget stop),
the named bound stack, `exact_selection`, `certify_schedule` (the first TMSAO-2 / TMSAO-1
certificates over `ExecutionScopeV1`); the section 6.1 corpus pinned (`bcir/tests/exact_fixtures.py`)
and proved 1,716/1,716 on 2 and 3 domains against code-free oracles; `eft.*` rows 0 / 1.0 / 1.0
on the proof rail, `optimize_scheduled.quality` 1.0, `solver.unproved.fraction` 0,
`solver.gap.p95` 0; the artifact is never replaced; G12 landed as S2-C — `gem.dispatch` (the law
as a table, one runner per region kind, `DispatchRecord` in every certificate), content-addressed
resumable states for the schedule, memory and selection solvers (run(b₁) + resume(b₂) = run(b₁+b₂)),
an incumbent at every interruption point, the ranker held to a permutation of the census,
`gem.diff.plan_diff`; `search.resume.unavailable` 393 → 0, `dispatch.incumbent.missing` 26 → 0,
`dispatch.unrecorded` 12 → 0; G6 landed as S2-D (affine first) — `kbcir.regions` (affine and
opaque regions: verifier, identity expansion, floor, named refusals; `region_graph`) and
`kbcir.objectives` (the typed registry admitted only with laws proved; `dag_best_path` reproduces
the min-plus path and the max-plus critical path), `gem.exact.certify_selection` + the dispatch
`path` kind; `regions.unexpanded.claims` 542 → 0, `objectives.unverified` 2 → 0, the native
guardrails unchanged A/B on this host; G13 landed as S2-E — `kbcir.workload.Workload` (the
declared `W`, digested with the scope, carried by every certifier), `kbcir.measured` (the
append-only content-addressed measured corpus with raw samples and the host attestation,
`replay_measured` over every logged episode, a corpus-bound `ReplayCertificate`), the portfolio's
(runtime, workload) table, the dispatch law's `measured` rail and `certify_measured` under the
two-target rule; `scope.workload.collisions` 36 → 0, `replay.subset.admitted` 24 → 0,
`dispatch.measured.unavailable` 12 → 0; Stage 2 complete, next Stage 3 (G14, S3-A))
(`docs/research/BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md`); resident UART/virtio drivers, Linux modules/UAPI, BCIR-Linux, native
IPC/kernel, live telemetry transports, reset/paranoid-exception execution. UART and
virtio-blk evidence must precede UAPI v1; direct behavior must stabilize before any IPC
transport. J6 hardware counters and J7 driver work are blocked on *access* (no PMU in
any available host — `BCIR_TARGET_ACCESS.md`), not code.

**ML-substrate closure.** Exact-width low-bit lanes/group-32 quantization (A1),
deterministic matmul schedule search (B1), closed-set content-addressed reverse AD (B3),
and the current Area-B library wrappers (B5) landed. Packed INT2–INT6 compute/wire
formats, activation quantization/outlier handling, portable schedule export plus measured
hardware evidence, and general higher-order/control-flow AD remain in
`docs/machine-learning/BCIR_ML_AI_INTEGRATION_ROADMAP.md`.

**Release and validation discipline.** Package `0.2.0` is current; `0.3b` is an
unreleased draft. Two-truth quarantine keeps learned policy off legality. Measured and
modeled evidence must stay labeled. Before publication run the complete local x86
inventory with at most two workers, C sanitizer/fuzz/memory gates, coherent LLVM/MLIR
gates, model parity, docs governance, and `git diff --check`; native Windows and ARM are
CI/hardware gates, not emulated locally. Do not count a capability skip as hardware proof.

**History and agent gotchas.** PRs #2–#638 cover the C++ seed, LLVM-first period, PR #153
oracle/law pivot, optimizer and C-front arcs, ML/telemetry/driver foundations, correctness
and portability work, C memory discipline, and driver/kernel roadmap reconciliation.
#639–#650 added consolidation/security passes, the hosted model lab, and three bounded
architecture labs (adaptive/byte-native/sequence-interface). #651–#739 is the ASN.1 era:
X.690 rail + R24 (#653–#654), the phase-A–H build-out (X.680 front-end, constraints, PER,
OER, XER, open types), the JER J1–J6 ladder (bounded oracle → schema plan → C twin →
family/profile rail → hosted SIMD J5 → certified K_BCIR selection J6 with real target
calibration), ECN in ~30 slices ending with R25 and an empty refusal list, the plan-driven
PER decoder, and PER/ECN canonicality closures. #740–#748: GEM+/TMSAO architecture +
frozen baseline harness + G0/G9, two 2026-08-12 security audits (Class A second-spelling /
Class B vacuous-check; the host-parser rule), tools-namespace and safetensors-mapping
fixes, and the setuptools-83-floor arc (#747 raised it; #748 opened as a revert, then
reversed course — the floor stands and a policy regression now rejects any lower floor).
#749 (merged): the maintained assurance rails — secret scanning, inventory-first
dependency audit, bounded fuzz/decoder campaigns, a malformed differential, subprocess
policy, and fail-closed independent review — hardened over 42 adversarial review rounds
and 240 graded findings. Its durable output is `docs/security/laws.md`: **24 gate-authoring
laws (L1–L24)**, each with witness tests and a C/C++ port note, plus the per-finding
harvest in `docs/security/pr749-harvest.csv` (20 NEW-LAW / 181 INSTANCE / 39 LOCAL). Read
that registry before writing or reviewing any gate. Side effects that are now repo facts:
the Python floor is **3.11** (the 3.10 TOML fallback is deleted, and a `python-floor` CI
job refuses to run on any other interpreter) and the newest CPython the package declares is
**3.15** (classifiers 3.11–3.15, each a CI cell; `check_latest.sh`'s `python` and `thorough`
legs and `oracle-llvm-latest` run on 3.15 — PY315), the packaged wheel is a tested artifact
(`bcir.tests.run_all` runs from an installed wheel, and `_REPO_ONLY_MODULES` is a
per-test-derived registry, not a per-module guess), and `tools/security/` carries shared
predicates — `git_index`, `proc_bounds`, `report_hygiene` — that every rail must reuse
rather than re-implement.
Gotchas: quick tier intentionally hides toolchains; thorough must use one coherent LLVM
major (23, with 22 still passing — an LLVM-18 host cannot build `mlir/`, honest skip). The default target is
host-adaptive. Keep local concurrency at two and never launch unbounded fuzzing,
inference, emulation, or nested build loops. Every change is judged on the newest
LLVM/Clang/MLIR 23 and Node 24 as well as on the CI-default Clang 18 / GCC 13:
`python3 tools/local/latest_toolchain.py status`, then `bash tools/local/check_latest.sh`
(skill `bcir-latest-toolchain`; CI's `*-llvm-latest` jobs and the `cmake-build` `clang23` cell
are the remote half) -- BUILD-2c's C11 `#embed` defect was green on 18 and red on 23.1.2. A new or moved C/C++ source is a
`runtime/manifest.json` edit first (the one list; CMake reads it, `tools/build/manifest.py --check`
holds every gate and harness to it, `test_build_manifest` injects the violations) — the #719
wiring trap closed by BUILD-1 (`docs/BCIR_BUILD_ROADMAP.md`: presets `gcc`/`clang`/`asan`/
`ubsan`/`tsan`/`fuzzer`/`mlir`, `ctest --preset build|all`, two workers everywhere).
New `test_*.py` files must be registered in `run_all.py`. Regenerate `STATUS.md` last;
regenerate this digest (`build_digest.py`) when its inventory drifts.
**2026-09-03 whole-system analysis** (`docs/research/BCIR_SYSTEM_ANALYSIS_2026-09-03.md`, PR #751):
every local gate green at PR #750 (quick + thorough tiers, C rail with clang/gcc sanitizers and
libFuzzer, docs governance, the six assurance rails, the MLIR rail on conda-forge LLVM 22.1.8);
Python 3.14.7 and 3.15.0rc2 pass the quick tier; clang 22/23 pass the C gates. Toolchain
lessons: build `bcir-opt` with the compiler that built the MLIR libraries (system g++ 13 objects
against conda's GCC-15-built archives crash at startup); set `LLVM_BIN` for the assemble-smoke
resolver. LLVM 23.1.0 is released and the rail needs one rename to compile on it
(`applyPatternsAndFoldGreedily` -> `applyPatternsGreedily` in `BCIRPromotePass.cpp`; LLVM 22
already provides the new name). The report's D1-D10 ledger lists the live documentation drift
(stale verifier-law ranges in ~20 docs, the LangRef's appended 3,190-line snapshot, the stale PER
hand-off note, ASN.1 roadmap self-contradictions) and §9 ranks the next slices.
**MLIR rail on LLVM 23 (PR #752, after the 2026-09-03 analysis).** `applyPatternsAndFoldGreedily`
was renamed to `applyPatternsGreedily` and all 51 `builder.create<OpTy>(...)` call sites became
`OpTy::create(builder, ...)` (both spellings exist in LLVM 22; the old ones are gone/deprecated in 23);
`mlir-rail-validate` now runs `llvm: ["22", "23"]`, the tool scripts try the `-23` names first, and
`tools/local/{setup_mlir,check_rail,env_mlir}.sh` take `MLIR_MAJOR` (default 23). Locally the rail
passed identically on conda-forge 22.1.8 and 23.1.0 (tblgen, IRDL, ODS, passes incl. asm-smoke,
malformed differential, bytecode, training tiers) built with each toolchain's own clang++.
The advisory half of the dependency audit is real from 2026-09-03: `security-assurance`
installs `pip-audit==2.10.1` and runs `audit_dependencies.py --require-advisory` — a resolved
run (pip's closure) and a floor run (each declaration at its lowest admitted version, which is
also what covers `setuptools`, dropped by pip-audit's scratch venv) reconciled against the
declared names; every other job asserts the inventory only. Dated findings and the currency
table: `docs/security/DEPENDENCY_AUDIT_2026-09-03.md`.

2026-09-04 full-surface dependency audit (`docs/security/DEPENDENCY_AUDIT_2026-09-04.md`,
evidence in `docs/security/audit-2026-09-04/`, tooling in `tools/security/audit/`): 0 known
vulnerabilities across 77 package-versions by two sources (pip-audit/PyPI API and an offline OSV
evaluation); every action/hook pin is a release commit; checkout/setup-python/cache/upload-artifact were
2–3 majors behind and moved to v7.0.1 / v7.0.0 / v6.1.0 / v7.0.1 in the follow-up PR; the runners' apt `nodejs` was
the EOL 18 line with 20 open Ubuntu advisories (dropped; the WASM tests run Node 24 through
SHA-pinned setup-node in the oracle jobs); the hosted train-to-C jobs audit their installed
closure with `audit_dependencies.py --installed` (exact public pins, engine in its own venv); kafka-python became the declared `telemetry-kafka`
extra (floor 2.3.2). A first-pass OSV false positive on torch (non-PEP-440 `last_affected`
values in PYSEC records) is root-caused in `osv_pypi.py`'s docstring. The audit's last two
dispositions followed: the vendored LLVM IR grammar (`training/llvm/10-grammar/llvm-ir.tm`) is
`llir/grammar` at its HEAD `05deced` (LLVM 15 syntax), verified against `llvm-as-23` with an
example that exercises exactly the delta; and clang-format is a measured policy — the hook
covers the C++ rails only (`mlir/`, `runtime/cpp`, reformatted once under the corrected
`.clang-format`), while `runtime/c` is deliberately dense hand-formatted C that no configuration
describes and is out of the hook's scope by declaration.

<!-- KNOWLEDGE:END -->

## Generated inventory (do not edit — rebuild with build_digest.py)

Top-level: ./bcir ./channels ./cmake ./database ./docs ./mlir ./runtime ./tools

### STATUS.md counts (generated source of truth)
| Metric | Value |
|---|---|
| Static Python `test_*` function inventory | **6382** across 467 files |
| Static MLIR ODS op-definition inventory (`mlir/include/BCIR/*.td`) | **134** |
| Static registered-pass inventory | **37** |
| Static MLIR fixture inventory (`mlir/test/`) | **135** files; 423 `expected-error` markers |
| Static runtime C source/header inventory (`runtime/c/`) | **518** files |
| Verifier-law negative-fixture tag inventory | **R1–R25** (25/25 present) |
| Registered hardware-channel inventory | **9** (cpu, fpga, gpu, memory, storage) |
| R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | R11 | R12 | R13 | R14 | R15 | R16 | R17 | R18 | R19 | R20 | R21 | R22 | R23 | R24 | R25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Channel | Kind |
|---|---|
| `arm64_neon` | cpu |
| `arm64_sve` | cpu |
| `fpga_systolic` | fpga |
| `hbm_pim` | memory |
| `nvidia_ptx` | gpu |
| `nvme_stream` | storage |
| `riscv_rvv` | cpu |
| `x86_avx2` | cpu |
| `x86_avx512` | cpu |

### docs/ heading map
- **docs/BCIR_AI_SYSTEM_ROADMAP.md** (462L): 1. The answer in brief · 2. What already exists, and where the seams are · 3. The unified system · 4. K_BCIR and GEM+ in the system: what changes, and the new · 5. The OS processes, on the kernel's IPC · 6. The slices · 7. Order, relative to everything else · 8. What this roadmap does not claim
- **docs/BCIR_ASN1_BUILDOUT_ROADMAP.md** (1603L): 0. The thesis: encoding rules are a realization choice · 1. Standards inventory (verified 2026-07-26) · 2. What is built (baseline taken at PR #670; §4 records the · 3. Dependency order · 4. The phases · 5. Sequencing recommendation after PR #670 · 5.1 Access limits on the remaining phases · 6. Stop conditions and decision boundaries · 7. Risk register · 8. What this is not · 9. Encoding-rule coverage, and the rules deliberately not bu · 10. Information objects beyond X.681, and the ASN.1 bindings
- **docs/BCIR_ASN1_COMPILER_COMPARISON.md** (328L): 1. What each one is · 2. Transfer syntaxes · 3. Schema language coverage · 4. What BCIR has that none of the other three do · 5. What the other three do that BCIR does not · 6. What to import, ranked · 7. What not to import
- **docs/BCIR_ASN1_JSON_ROADMAP.md** (1286L): 1. Decision · 2. Source-backed baseline (taken at PR #670; §7 tracks what · 3. Standards and terminology · 4. Trust and ownership contract · 5. Compiled schema and lowering contract · 6. K_BCIR selection and artifacts · 7. Delivery phases · 8. Validation and performance method · 9. Driver and kernel boundary · 10. Risk register · 11. References
- **docs/BCIR_ASN1_X690_ABI.md** (625L): 1. The stance: DER out, BER in · 2. Coverage · 3. The BCIR-StreamPack module · 3a. The DER → native fast path · 3b. The BCIR-ExecutionPlan module · 3c. The BCIR-ControlPlane module · 4. The BCIR-ArtifactBundle module · 5. The laws · 6. The law rail (R24) · 7. Trust boundary · 8. Transfer syntax identity · 9. Validation
- **docs/BCIR_BUILD_ROADMAP.md** (487L): 1. Why: the shell build, measured · 2. Principles · 3. Target layout (BUILD-1) · 4. CTest mapping · 5. Dependencies and submodules · 6. Platform and compiler policy · 7. What stays in shell · 8. The BCIR Make file and the smart task runner (BUILD-6..8) · 9. The ladder · 10. State (BUILD-1's own runs, 2026-10-04)
- **docs/BCIR_CODING_ROADMAP.md** (108L): Start with a runnable LLVM course · Indexed curriculum · Expansion by prerequisite · Open-source intake and grading · Decision record
- **docs/BCIR_INTERFACE_PHASE_ROADMAP.md** (511L): 1. The answer in brief · 2. Why this order, and how it meets Unicode · 3. The slices · 4. Qualification: what it takes to claim ASN.1 is faster or · 5. The minimal compiled JSON format (IF-10) · 6. Native networking, in the driver order · 7. Order, relative to everything else · 8. What this roadmap does not claim
- **docs/BCIR_JSON_PROGRAM_REPRESENTATION.md** (377L): 1. The proposal, restated precisely · 2. Prior art, because none of the core ideas are new — and t · 3. Three claims in the proposal that must be corrected befor · 4. The three deficiencies, and the mechanisms that answer th · 5. Control flow as a cost problem — the technically stronges · 6. Self-modification: the staged model · 7. Phase ladder · 8. What this changes in the existing roadmaps · 9. Risk register · 10. References
- **docs/BCIR_LANGREF.md** (2386L): 0. Stance · 1. The multi-level IR · 2. Central equation · 3–9. Laws (summary) · 10. Verifier laws (R1–R25) · 11. Rewrite laws (the building-blocks engine) · 12. Lowering contracts · 13. Learning placement (normative policy) · 14. The two-truth separation (MOPC) · 15. The enriched-operad memory interface (the higher intelli · 16. BCIRQ8 v1 decoder-artifact contract · 17. ASN.1 in BCIR · 18. Conformance profiles and external-contract boundary
- **docs/BCIR_LANGUAGE_AND_SYSTEMS_ROADMAP.md** (810L): 1. The answer in brief · 2. One architecture, eight responsibilities · 3. Status ledger · 4. The programs · 5. Dependencies · 6. Suggested order (proposal for the owner, not a decision) · 7. Where the design pages and the repository disagree · 8. Risks · 9. What this roadmap does not claim · Sources
- **docs/BCIR_LANGUAGE_EVALUATION_ROADMAP.md** (221L): Frozen baseline · What can we attribute to Unicode? · Lesson sequence · Measurement and promotion · Education reporting · Kernel and driver handoff · Semantic grounding before fusion · Semantic generalization and database execution · Intel Phase 1 · Intel Phase 2
- **docs/BCIR_MACHINE_CODE_HAL_ISA_AUDIT.md** (219L): 0. Executive verdicts · 1. The machine model as built (the "BCIR ISA") · 2. The toolchain as built · 3. What the research docs add to the frame · 4. HAL/ABI as built · 5. The ABI ledger (what is frozen today) · 6. The gap register — the MC-track (code-backed) · 7. Standing positions this audit confirms (no change needed)
- **docs/BCIR_MASTER_ROADMAP.md** (687L): 1. Mission and non-negotiable invariants · 2. Architecture and current baseline · 3. Dependency order · 4. Active workstreams · 5. Program milestones · 6. Release policy · 7. Validation and publication gate · 8. Decision boundaries · 9. Risk register · 10. Document ownership · 11. Immediate priority queue
- **docs/BCIR_NATIVE_OBJECT_GATE.md** (152L): 1. The decision · 2. The warranted slice (done): real native objects end-to-en · 3. GO criteria — what would warrant BCIR-native isel · 4. STOP criteria — if a native-isel experiment is taken · 5. Current verdict and evidence boundary
- **docs/BCIR_ORACLE_INVENTORY.md** (223L): Summary · Hot paths · C twins · C++ twins · MLIR twins · Python-only, by package
- **docs/BCIR_QUALIFICATION.md** (300L): The model: BCIR-Docs-860K · The pipeline and its checks · Results · Reproduce · What is not claimed
- **docs/BCIR_Repo_Structure.md** (239L): 1. Top-level ownership · 2. Oracle package (`bcir/`) · 3. Law rail (`mlir/`) · 4. C and C++ runtime classes · 5. Contract ownership · 6. Documentation taxonomy · 7. Build and validation entry points · 8. Change-placement rules
- **docs/BCIR_TARGET_ACCESS.md** (133L): 1. Privilege is not capability · 2. What the two available hosts actually provide · 3. What each open phase needs · 4. The bare-metal targets that would unblock it · 5. How to record a new host
- **docs/BCIR_UNICODE_DATABASE_SLM_ROADMAP.md** (311L): 1. What happened to the original documents · 2. Interface boundary · 3. Delivery sequence · 4. Model selection and the next handoff
- **docs/BCIR_UNIVERSAL_INTERFACE_ROADMAP.md** (628L): 1. Reuse the implemented foundation · 2. Four compatibility contracts · 3. Interface description and registry design · 4. Provider and frontend portfolio · 5. IPC: the service contract above the selected transport · 6. ABNF and internet protocol interfaces · 7. Cryptographic syntax and provider integration · 8. Compiler, ML and TMSAO integration · 9. Gateable implementation order · 10. Conformance and performance qualification · 11. The 2026-12-11 blueprint: feature import, tiers and mini · Source ledger
- **docs/BCIR_WIKIPEDIA_ROADMAP.md** (89L): Delivery order · Storage design and cost · Query, training and evaluation
- **docs/DEVELOPMENT_HISTORY.md** (15969L): 1. The development method · 2. The PR arc (eras) · 3. Condensed dated changelog · 4. Capability closure ledger migrated from the former master · 5. Where the detailed notes live now
- **docs/ONBOARDING_DEEP_DIVE.md** (320L): 1. Read this first · 2. The three implementation rails · 3. From source to execution · 4. Core semantic and optimizer packages · 5. Frontends, lowering, and machine boundary · 6. Runtime memory and ownership · 7. Models, training, and BCIRQ8 · 8. Drivers, kernel, telemetry, and IPC · 9. Current evidence boundary · 10. Validation workflow · 11. Reading and change-placement map
- **docs/PARITY.md** (557L): Enum value parity (normative) · Concept parity · Python ↔ C artifact and runtime parity · Python ↔ C frontend twin (`runtime/c/`) · Worked-example parity · Generated, adversarial parity (the proof, not the hope) · How parity is enforced today
- **docs/PERFORMANCE_AUDIT.md** (149L): 1. Gate and evidence contract · 2. Defects and bottlenecks found · 3. Local before/after evidence · 4. What remains hardware- and workload-gated
- **docs/RELEASE_NOTES_0.3b.md** (147L): Candidate baseline already landed · Release blockers · Explicit non-goals · Candidate validation
- **docs/REPO_CURRENT_STATE_AUDIT.md** (434L): Snapshot · Confirmed strengths · GEM+ and the TMSAO ladder (2026-10) · Confirmed limitations · Recommended next milestones · Changelog
- **docs/STATUS.md** (51L): Verifier-law negative-fixture inventory (R1–R25) · Hardware channel / target matrix · Runtime C components
- **docs/VISION_ALIGNMENT_AUDIT.md** (242L): 1. Thesis under audit · 2. Scorecard · 3. C as registry definition and macro target · 4. IR ownership, machine edges, and backend boundary · 5. Certified optimization and AI substrate · 6. Model inference, training, and C++ boundary · 7. Driver, kernel, telemetry, and IPC alignment · 8. Highest-leverage remaining work · 9. Bottom line
- **docs/kernel/BCIR_ACPI_AML_ROADMAP.md** (392L): 0. The answers in brief · 1. Who does what · 2. Tables as ECN schemas: the loader the codec rails generat · 3. The interpreter and the mediation policy · 4. What the platform says about its SMM, recorded as evidenc · 5. The BCIR ASL/AML subset · 6. Emulation first · 7. Differential testing: the reference rail · 8. Specification discrepancies found while planning · 9. Costs and risks · 10. The rungs · 11. What this document does not claim · 12. Sources
- **docs/kernel/BCIR_ALIAS_FACTS.md** (214L): The facts · Every emitter · R12 · The self-checks · The rows · What LLVM gains, measured · Not claimed
- **docs/kernel/BCIR_AMD_AI_DRIVER_ROADMAP.md** (383L): 0. Executive strategy · 1. The honest starting point · 2. The vertically-integrated stack · 3. The phased build order · 4. The three device classes (never one) · 5. The per-project interop ledger · 6. The ML-framework supplement boundary · 7. The deferred Phase-0 Linux inheritance (scope, not build) · 8. Risks / messaging discipline · 9. Recommended next steps (ranked)
- **docs/kernel/BCIR_ARTIFACT_BUNDLE_ABI.md** (273L): 1. Wire conventions and limits · 2. Header (128 bytes) · 3. Directory entry (448 bytes) · 4. Kinds and payload formats · 5. Compatibility and deterministic selection · 6. Interfaces and backend boundary · 7. Additive ASN.1 transfer syntax · 8. Binary compatibility strategy · 9. Conformance
- **docs/kernel/BCIR_CONTROL_PLANE_ABI.md** (329L): Conventions · Envelope · Header (64 bytes, one cache line; every `u64` at an 8-aligne · Kinds, bodies, capabilities and reasons · Digests · The wire laws (keyless; both rails, before publication and a · The resident plane (the semantic trust boundary) · Gates · Where the record travels · Versioning (the freeze) · Not claimed
- **docs/kernel/BCIR_DATA_MOVEMENT.md** (287L): The spec · The transform M → M′ · Semantic Swap · The planner · The laws (`verify_movement`) · The plan as bytes: v3 · What is not claimed · Evidence
- **docs/kernel/BCIR_DATA_PLANE_HANDOFF.md** (224L): The pack table · The per-step freeze (the dynamic-graph builder) · The Stage 3 exit flow · Gates · Not claimed
- **docs/kernel/BCIR_DELTA_CHAIN.md** (253L): The declared delta (v0) · The plan — `IncrementalOffer` and `IncrementalPlan` · The pack — `PackState` · The verdict — `VerifyState` · The gates · Measured · Not claimed
- **docs/kernel/BCIR_DMA_BLUEPRINT.md** (2453L): 0. Purpose, scope, and how to use this document · 1. The normative DMA model · 2. The variant matrix · 3. How A2's descriptor ring maps onto each controller · 4. The laws (D-laws) · 5. The simulated controller's behavioral contract · 6. The build slices (a proposal: D0–D7, not milestones) · 7. Errors and inconsistencies inside the documents (provenan · 8. Open questions for the user
- **docs/kernel/BCIR_DRIVER_KERNEL_ROADMAP.md** (1169L): 1. Mission and product split · 2. Current baseline · 3. The BCIR driver package contract · 4. Execution, telemetry, and continual optimization · 5. Driver maturity and build order · 6. BCIR-Linux: compatibility oracle and experimental fork · 7. Universal ABI, POSIX compatibility, and IPC · 8. Validation and promotion policy · 9. Risks and stop conditions · 10. Historical rationale retained from roadmap v1
- **docs/kernel/BCIR_ESCAPE_ANALYSIS.md** (267L): The analysis · The answers · The reports (both rails, byte for byte) · What is not claimed · Evidence
- **docs/kernel/BCIR_EVENT_TIMER_BLUEPRINT.md** (1564L): 0. Purpose and scope · 1. The normative timer model · 2. The variant matrix · 3. The laws (T-laws) · 4. A simulated timer's behavioral contract · 5. Where a timer meets BCIR's event phases and the measureme · 6. The build slices T0–T7 (a proposal, not milestones) · 7. Errors and inconsistencies (provenance notes, never adopt · 8. Open questions for the user · Appendix A — Derived arithmetic (none of this is printed in
- **docs/kernel/BCIR_EXECUTION_PLAN_ABI.md** (269L): Conventions · Header (64 bytes, cache-line aligned; every `u64` at an 8-al · Body (sequential, length-prefixed) · Trailer · The wire laws (both rails, before publication and again on r · Semantic trust boundary · Readers · Where the plan travels · v2 (append-only): the liveness domain and the lifetime ticks · v3 (append-only): the move tail and the binding (G8) · The explicit-placement flag (G19) · Versioning (the freeze)
- **docs/kernel/BCIR_HAM_MEMORY_FABRIC.md** (284L): 1. Decision · 2. What the proposal got right—and what required correction · 3. Source-backed inventory · 4. Semantic metadata and planning contract · 5. Lowering and verification · 6. Context shards: transport crystallized artifacts, not “ne · 7. Dual-rail optimization memory · 8. Tiny-model placement · 9. Driver/kernel/firmware sequence · 10. Acceptance and promotion
- **docs/kernel/BCIR_LIVE_RING_ABI.md** (329L): Conventions · The region · Geometry laws (in this order, both rails) · Ownership: attach, detach, takeover · Publishing (the producer) · Consuming (the consumer) · The accounting law · Memory ordering (the C11 argument) · Peer death and the SPSC contract · Payloads · Gates · Relation to the other surfaces · Versioning
- **docs/kernel/BCIR_PLANNER_ABI.md** (374L): Conventions · BKPI — the planner input · BKPR — the realization · The planner, step by step · The budgeted planner (N14) · BKPB — the binding, and the native hydrate (CXX4) · Gates · Not claimed
- **docs/kernel/BCIR_PLAN_SIGNATURE_ABI.md** (97L): Why detached, and not an ExecutionPlan v4 record · PlanStatementV1 (272 bytes, little-endian) · TrustStoreV1 (8 + 56n bytes, little-endian) · The verdict · Evidence
- **docs/kernel/BCIR_PLATFORM_VM_AND_SENTINEL_ROADMAP.md** (309L): 0. The answers in brief · 1. Who does what · 2. The BCIR platform VM · 3. Containment across a heterogeneous stack · 4. The telemetry sentinel · 5. Emulation first · 6. The slices · 7. Risks · 8. What this document does not claim · 9. Sources
- **docs/kernel/BCIR_ROOT_OF_TRUST_ROADMAP.md** (322L): 1. Who does what · 2. The chain, stage by stage · 3. What BCIR defines · 4. Emulation first: debugging without bricking · 5. The rungs · 6. RoT0's draft decisions (2026-11-07) · 7. Open questions RoT0 answers · 8. Sources
- **docs/kernel/BCIR_SHARD_MANIFEST_ABI.md** (177L): Conventions · What shards · The frame and the shards · The manifest · Wire laws (in this order, both rails) · Reassembly: one total predicate · Admission at the node · Gates · Relation to the other surfaces · Not claimed
- **docs/kernel/BCIR_STREAMPACK_ABI.md** (245L): Conventions · Header (64 bytes, cache-line aligned) · Body (sequential, length-prefixed) · Trailer · v2 (append-only): pipelined phases + double-buffer prefetch · v3 (append-only): on-wire segment dispatch + channel · v4 (append-only): per-resource generation vectors (R11) · Semantic trust boundary (R10/R11 in C) · Versioning (the freeze) · Why a frozen ABI now
- **docs/kernel/BCIR_UART_DRIVER_BLUEPRINT.md** (1537L): 0. How to use this document (for the implementing model) · 1. The normative 16550 device model · 2. The variant matrix (what the registry must parameterize) · 3. Field-reality quirks (research; not in any datasheet) · 4. Architecture: how each piece maps onto existing BCIR mach · 5. The build slices · 6. Performance model and gates (what "MAX performance" means · 7. ML placement summary (the compliance card) · 8. Simulated-16550 behavioral contract (condensed; the sim t · 9. Deferred items (and why) · 10. Process requirements (restated, with anchors) · 11. Acceptance checklist (the definition of done for the pro · 12. Proposed extension U10–U15 (from the 2026-10-27 review;
- **docs/kernel/HARDWARE_VALIDATION.md** (109L): What IS validated here (real, measured — `bcir/tests/test_si · What is BLOCKED in this sandbox (and why) · The rig required for FULL hardware validation · The runbook (push-button) · Honest status line
- **docs/kernel/HETEROGENEOUS_CHANNELS.md** (152L): The problem it solves · The abstraction (`bcir/channels.py`) · The unified core — every channel plans the same way · Heterogeneous orchestration — one binary graph across the to · Cross-device placement cost (fabric/sync) · Adding a backend (the extension path) · Status
- **docs/kernel/SIGNAL_REGISTRY.md** (130L): What it is · Core types · Providers · Builders + the channel↔provider mapping · Honest real/unavailable split (typical sandbox) · Status and pre-driver boundary
- **docs/kernel/SYCL_INTEROP.md** (137L): Integration order for physical HAM and native IPC · Resident dispatch (the channel executes) · The bright line: SYCL is a compiler MODE, not a `c.call.libm
- **docs/kernel/TELEMETRY_ENVELOPE_ABI.md** (234L): The envelope · The wire laws (one order, both rails, encoder and decoder) · The signal definition table · Continuity: one predicate · Intake · Replay: the transport's witness, kept · Gates · Not claimed
- **docs/kernel/TELEMETRY_FRAME_ABI.md** (163L): Conventions · Frame · Resync semantics · Host decode reuses RT3 (two-truth) · Frozen-v1 scope and pre-driver extension · Egress over UART (documented adapter, not built here)
- **docs/kernel/TELEMETRY_PIPELINE_RESEARCH.md** (320L): 0. What BCIR already has (the substrate this builds on) · 1. Layered model of telemetry sources (where each tool sits) · 2. Metric taxonomy → BCIR cost dimensions · 3. Abstractions worth copying (the design DNA) · 4. Gaps to add to BCIR's existing surfaces · 5. Recommended architecture (vendor-neutral, two-truth-safe) · 6. Suggested build order (each a gated segment) · 7. Driver/kernel integration gate · Sources
- **docs/languages/BCIR_GENERATOR_ROADMAP.md** (391L): 1. The answer in brief · 2. The design in one page · 3. Where it lives and how to run it · 4. The ladder, GEN-0 to GEN-19 · 5. The Grammar Laws, GL1–GL16 · 6. Threat model (GEN-0) · 7. Compatibility inventory (GEN-0) · 8. Migration rungs, M0–M10 · 9. Measurement: what may be claimed · 10. Decisions · 11. Place in the interface program and the dependency order · 12. What this roadmap does not claim · 13. Sources
- **docs/languages/BCIR_GRAMMAR_ABI.md** (308L): 1. The artifact · 2. Ownership · 3. The status model · 4. The shared types · 5. The scanner · 6. The parser · 7. Verification of this contract · 8. Versioning
- **docs/languages/BCIR_GRAMMAR_LANGREF.md** (465L): 1. What a grammar is · 2. The file · 3. Regular expressions · 4. Scanning semantics · 5. Grammar analysis · 6. Typed actions · 7. Parsing strategies · 8. The canonical form and the digest · 9. Limits · 10. Refusals · 11. The packaged grammars
- **docs/languages/CFRONT_GUIDE.md** (889L): Quickstart · Command-line options · Diagnostics · The target ABI matrix · The LLVM-backend fallback contract · Pointer-bounds policy (LangRef §4) · Pointer-lifetime policy (R21, LangRef §10) · Timing annotations (R19/R20, PORT-3) · Inline assembly (ASM1) · Port-mapped I/O (ASM2) · Hardware barriers (ASM3) · What's supported · Known limits
- **docs/languages/CPP_HANDOFF_BOUNDARY.md** (221L): Honest depth (read this first) · Why a boundary at all · What stays on the C/IR rail (below the boundary) · What crosses to C++ (above the boundary) · The seam · Why C++ (and not C / IR) · What is built · Risks and follow-ups (what remains, deliberately)
- **docs/languages/C_MEMORY_DISCIPLINE.md** (104L): Runtime classes · Required ownership rules · Direct driver ABI first · IPC boundary · Validation cadence
- **docs/machine-learning/BCIR_ML_AI_INTEGRATION_ROADMAP.md** (1415L): 0. Stance — why an IR becomes intelligence · 1. The intelligence already in BCIR (the substrate this buil · 2. The ordered build-out · 3. The continuous-development discipline (how every layer ke · 4. Capability-track placement (do we need CT6 / CT7?) · 5. Risk register / honest boundaries (out of the dreamy pote · 6. AI-substrate closure register · 7. Open-weight model ingestion (GLM / Gemma / Qwen) — the LL · 8. Feasibility audit — the deeper-integration program (2026- · Native C decoder training
- **docs/machine-learning/BCIR_NATIVE_DECODER_TRAINING.md** (814L): Implemented contract · Using the trainer · The train rail (TRAIN-RAIL) · The step as a GEM+ program (NDT-GEM) · Evidence and scope
- **docs/machine-learning/BCIR_PYTHON_NATIVE_BOUNDARY_AUDIT.md** (176L): 1. Verdict · 2. Scope and method · 3. Native surface implemented by this audit · 4. Safety, determinism, and portability contract · 5. Bounded local evidence · 6. Complete placement register · 7. Next native milestones
- **docs/machine-learning/BCIR_WHOLE_MODEL_REFERENCE.md** (313L): 1. The overlap — BCIR already owns the reference numerics · 2. What landed and what remains · 3. What NOT to import · 4. Where each piece lands (anchored homes) · 5. Build-slice status (WMR-1 … WMR-4) · 6. The larger implication — closing the train → export → ser · 7. Coherence with the rest of the system · Native C decoder training
- **docs/machine-learning/ML_LANGUAGE_PLACEMENT_ANALYSIS.md** (396L): 1. Executive summary — the thesis · 2. The five placement criteria · 3. The four language tiers · 4. The classification table (the heart) · 5. The migration map · 6. Conclusion — the clean hierarchy
- **docs/machine-learning/OPENAI_BCIR_INTEGRATION_RESEARCH.md** (466L): 1. Repository capability map · 2. Current OpenAI developer capability research · 3. How deep ChatGPT can integrate into BCIR · 4. Proposed architecture · 5. Proposal versions · 6. Recommended next implementation steps · 7. Core conclusion
- **docs/machine-learning/THIRD_PARTY_MODELS.md** (129L): Maykeye/TinyLLama-v0 · CUDA-LLM comparison boundary · TinyStories dataset planned for BCIR-TinyStories-32M · Adaptive-architecture research boundary · Byte-native architecture research boundary · Sequence-interface and progressive-growth research boundary
- **docs/research/BCIR_17PAPER_600M_TO_1B_ARCHITECTURE_AND_OPTIMIZATION_REPORT_2026-12-06.md** (264L): 0. Executive Summary & Confirmed Hardware Scope · 1. Native BCIR Kernel Library (Landed in PR #839 — Verified · 2. Corpus & Stage 0 Exhaustive Exact-AD Verification · 3. Stage 1: Controlled Exact-AD `~14M` Proxy Screen & Update · 4. Stage 2: Validated Matched 3-Seed `600M` Shootout (`stage · 5. Stage 3: Checkpoint-Loaded Full-Model Serving, Real-Prefi · 6. Revised Engineering Recommendations & Next Kernel Sprint
- **docs/research/BCIR_600M_OPT_ASN1_PYTORCH_THROUGHPUT_REPORT_2026-12-02.md** (448L): 0. Executive Summary & Confirmed Host Hardware Scope · 1. Analysis of PR #827–#829 Native C / C++23 / MLIR Expansio · 2. Analysis of ASN.1 Encoding Stack Through PR #814 & Archit · 3. Three-Model 600M Comparative Analysis & Speedup Decomposi · 4. Kernel Targets (1) & (2): Chunkwise WY `GDN-2` Prefill & · 5. Target (3): 3-Tier `BCIR-HAM` Sharding/Caching, `L3–L1` H · 6. Verification & Reproducibility Gate
- **docs/research/BCIR_ADVANCED_TECHNIQUE_TRIAGE.md** (257L): The framing that decides most of the list · A. Already built · B. Already in the GEM+ roadmap · C. LLVM's job — BCIR's job is to supply the fact · D. Genuinely new — the roadmap additions · Summary: what changes in the roadmap
- **docs/research/BCIR_ASM_XEON_TRAINING_AND_ARCHITECTURE_REPORT_2026-12-14.md** (287L): 1. Host Silicon Assessment & Why Haswell-EP Diverges from Gr · 2. BCIR Haswell-EP Assembly Kernel Architecture (`runtime/c/ · 3. Empirical Kernel Verification & `ASM-1..ASM-6` Controls · 4. Ten-Arm Architecture Bake-Off on Haswell-EP (Gradcheck -> · 5. Haswell-EP 7.8 GiB Training Sizing Recommendations
- **docs/research/BCIR_AVX2_MIXER_UNICODE_SLM_VS_PYTORCH_REPORT_2026-12-27.md** (293L): 1. Executive Summary & Synthesis of PR #844–#870 Cross-Exami · 2. Production Haswell-EP Kernel Registry Extension (`KERN_13 · 3. Stage 0: Mandatory Parity Gate & Haswell-EP Microkernel R · 4. Track 1: End-to-End Training — BCIR AVX2 vs. PyTorch 2.16 · 5. Track 2: Cached `B=1` 4K Decode on Trained L1 Checkpoints · 6. Track 3: Native UC-8b Unicode, SLM-7 Staged Transfer & `K · 7. Architecture Recommendations & Next Engineering Targets
- **docs/research/BCIR_BACKEND_OPTIMALITY_AND_KERNEL_GATES_2026-10-20.md** (426L): 1. Pinned baseline and the pending PX ladder · 2. Distinguish the kinds of optimality gap · 3. Comparator routes and what each isolates · 4. Gap register beyond integer-affine addressing · 5. Test catalogue · 6. Admission of new IR operations and pre-LLVM transformatio · 7. Hardware intimacy: make it a measurable contract · 8. When to start drivers, IPC and the bootable OS · 9. Gateable implementation slices and integration order · 10. Reproducible result and pass/fail policy · Source ledger
- **docs/research/BCIR_C_SUBSET_AUDIT_2026-11-10.md** (1173L): 0. The answers · 1. The subset, as it stands · 2. Method · 3. Results · 4. The expansion ladder · 5. Subsystems · 6. Order
- **docs/research/BCIR_DRIVER_IPC_AI_QUALIFICATION_2026-10-20.md** (282L): 1. Current source and continuity evidence · 2. Make AI workloads part of driver qualification · 3. One evidence chain from dataset to result or checkpoint · 4. What the kernel IPC should optimize · 5. BCIR JSON and universal serialization have two roles · 6. Workload experiments to attach to the existing gates · 7. The dependency order into physical HAM and SYCL · 8. Concrete next work and completion boundary
- **docs/research/BCIR_ENCODING_RULE_PLACEMENT_2027-01-01.md** (330L): 1. The answer · 2. What a boundary can require · 3. The boundaries · 4. What the verdicts rest on · 5. Times on one host (indicative) · 6. How to run it again
- **docs/research/BCIR_FP_400M_PRECISION_AND_APPROXIMATION_REPORT_2026-12-01.md** (170L): 0. Executive Summary & Architecture Decision Matrix · 1. Gate-0 Provenance, Exact Mixer AD Verification & 400M Siz · 2. True Latent-Cache Packed-Storage 400M Decode vs 17-Format · 3. Live 400M & Multi-Seed 10M Training Frontier (`Stage 2`) · 4. `BCIR-FP` §7 Experiments A–D: `NEC-Net`, Unclipped Whole- · 5. Limitations & Open Scope
- **docs/research/BCIR_GAME_OPTIMIZATION_ROADMAP.md** (442L): 1. The exact-vs-approximate split — the load-bearing thesis · 2. The overlap — what BCIR already embodies (map, don't re-b · 3. Per-game principles — the full ledger · 4. Lessons applied to **GEM** (the StreamPack hot path) · 5. Lessons applied to **K_BCIR** (the tropical cost model, e · 6. Lessons applied to the **StreamPack ABI** (frozen artifac · 7. Ranked build slices · 8. Risks & myth-flags · 9. The bottom line
- **docs/research/BCIR_GEMPLUS_ASN1_ML_PERFORMANCE_2026-10-10.md** (390L): Source and measurement scope · 1. GEMplus and StreamPack scaling · 2. Latest generated ASN.1 C codecs · 3. Machine learning library: kernel-level comparison · 4. Recommended next update, in priority order · 5. Reproduction and validation
- **docs/research/BCIR_GEMPLUS_ROADMAP.md** (1481L): 0. The measurement discipline, and why it comes first · 1. Scope identity: `S` · 2. Certificate classes · 3. The slices · 4. The sublinearity question, answered precisely · 5. The learned-optimization boundary · 6. Order of work — the six stages · 7. What this roadmap will not claim · 8. Current state, 2026-09-30 · 9. The completion ladder (2026-10-06)
- **docs/research/BCIR_GEMPLUS_TMSAO_AUDIT_2026-10-06.md** (610L): 1. Verdict · 2. What landed, PR by PR (#758 to #808, training excluded) · 3. Item-by-item audit of the original plan · 4. Defects and gaps found by this audit · 5. The Python oracle: what the measurements say about migrat · 6. Documentation debt · 7. Remaining work, in priority order · 8. How this was checked
- **docs/research/BCIR_GEMPLUS_TMSAO_STAGED_PLAN_2026-09-04.md** (346L): 0. Inputs · 1. Executive summary · 2. Disposition of the assessment against `main` at #757 · 3. Measurement today · 4. What the assessment lacks · 5. The three emphases · 6. The re-staged program · 7. The sections, in order · 8. Decision rules and what this plan will not claim · 9. Sources
- **docs/research/BCIR_GEOMETRIC_HEAD_REVIEW_2026-10-19.md** (2931L): 1. The research, in brief · 2. What the tree confirms, and what it corrects · 3. Method notes · 4. What the tree adopted, and what stays open · 5. GEO-2: the studies rerun from their bundles (2026-10-22) · 6. INFER-ATTN: the inference update the comparison named (20 · 7. ATTN-RATE: the attention's own rate (2026-10-22) · 8. BWD-WIDTH: the training update at long context (2026-10-2 · 9. BWD-LONG: the backward at long context (2026-10-22) · 10. ATT-CONTIG: a head's rows its task's own (2026-10-23) · 11. FWD-STRIP: the stored forward a strip at a time (2026-10 · 12. P-LOWER: the probabilities past the diagonal left unwrit · 13. BWD-KEEP: every probability-adjoint tile evaluated once
- **docs/research/BCIR_GRAPH_PRECISION_G5_AND_GEOMETRIC_GROWTH_REPORT_2026-12-07.md** (167L): Executive Verdict · 1. Stage 1 (G5) — Graph-Aware Precision, Rounding & Accumula · 2. Stage 2 (N1–N5) — Streaming Feedback, Scientific Stepping · 3. Stage 3 (G1–G4) — Geometric Growth Models for Neural Netw · 4. Stage 4 (N6) — `50.48M` Multi-Seed Exact-AD Precision Swe
- **docs/research/BCIR_GRASSMANN_SEMIGROUP_FK_ANALYTIC_REPORT_2026-12-25.md** (201L): 1. Executive Summary & Architectural Verdicts · 2. Stage 1 Mandatory Verification Gate (100% PASS) · 3. Track A: Grassmannian Wedge + `A6_MPK32_WideGQA` and Arch · 4. Track B: Mathematical Foundations (`M1`–`M5`) & Novel The · 5. BCIR Python Conformance Oracle (`bcir/kbcir/semigroup_ana · 6. Recommended Next-Phase Engineering Recipe
- **docs/research/BCIR_HAM_ISA_BENCH_2026-12-24.md** (238L): Bottom line for HAM · The host · Tier envelope (one core unless noted) · The ISA ladder · Data movement · KV-cache access patterns (for K5) · Multi-core · HAM recommendations · Systems engineering approach · Method, files and rerunning
- **docs/research/BCIR_HASWELL_V3_L3_THP_FUSED_EXP2_Q8_REPORT_2026-12-29.md** (155L): 1. Executive Summary · 2. Track 3: Direct C/C++ Microkernel Roofline (`KERN_0`, `KE · 3. Track 2: Zero-Python Pure C/C++ 4K Cached Decode — Crossi · 4. Track 1: Training vs. Same-Session JAX `0.12.2` OpenXLA C · 5. Verification Gates Executed
- **docs/research/BCIR_HASWELL_V4_TROPICAL_PEEPHOLE_NDTMEM_REPORT_2027-01-01.md** (145L): 1. Executive Summary · 2. Track 3: Direct C/C++ Microkernel Roofline (`KERN_0 .. KE · 3. Track 2: Zero-Python Pure C/C++ 4K Cached Decode (`KERN_2 · 4. Track 1: NDT-MEM Training vs. Same-Session JAX `0.12.2`, · 5. Verification Gates Executed
- **docs/research/BCIR_IF10_COMPILED_JSON_2026-12-20.md** (66L): H1, schemaless: **STOP** · H4, canonical identity: **GO** · Not measured here
- **docs/research/BCIR_IF10_INFERRED_CONSTRAINTS_2026-12-20.md** (43L): H3, inferred constraints: **STOP** · Not inferred here
- **docs/research/BCIR_IF10_SCHEMA_BOUND_JSON_2026-12-20.md** (45L): H2, schema-bound: **STOP**
- **docs/research/BCIR_IF13_CSN1_2026-12-20.md** (225L): The sources · What the extraction had to know · The census · The codec's reading of the notation · Fixtures derived from the specification · Against an independent implementation (SI-11) · The live differential (2026-12-22, run by hand) · What is not done
- **docs/research/BCIR_IF9_CERTIFICATES_2026-12-20.md** (60L): Claims · Verdicts by host class · Rows
- **docs/research/BCIR_IF9_GENERAL_SERIALIZATION_2026-12-20.md** (431L): Claims · Verdicts by host class · Rows
- **docs/research/BCIR_IF9_ITS_SIGNED_2026-12-20.md** (55L): Claims · Verdicts by host class · Rows
- **docs/research/BCIR_IF9_JSON_DOCUMENTS_2026-12-20.md** (294L): Claims · Verdicts by host class · Rows
- **docs/research/BCIR_IF9_TELECOM_S1AP_2026-12-20.md** (56L): Claims · Verdicts by host class · Rows
- **docs/research/BCIR_INTEL_AVX2_VS_JAX_OPENVINO_GGML_ORT_REPORT_2026-12-28.md** (184L): 1. Executive Summary · 2. Production Haswell-EP AVX2 Kernel Upgrades (`KERN_16` v2, · 3. Track 3: Direct C/C++ Microkernel Roofline (vs. Standalon · 4. Track 1: Training & Recurrence vs. JAX `0.12.2` (`jax.jit · 5. Track 2: Zero-Python Pure C/C++ Cached 4K Decode (`B=1, 2 · 6. Reproducibility & Verification Checklist
- **docs/research/BCIR_ITS_ASN1_BINARY_STUDY.md** (517L): 0. The answer · 1. The 2015 study · 2. Method: one abstract value, every encoding · 3. Size · 4. Time · 5. Memory · 6. The C refactor (C-PERF) · 7. What the study found wrong in BCIR, and fixed · 8. ECN: binary is an encoding of the same abstract value · 9. Threats to validity · 10. Reproduction · 11. Next
- **docs/research/BCIR_KV_HW_MATH_CODESIGN_XEON_REPORT_2026-12-25.md** (411L): 1. Cross-Examination of BCIR PRs #832–#862 (and Modular-AI P · 2. Mathematical × Haswell-EP Hardware Audit of All 13 Unique · 3. Complete BCIR Registry ID Schema for Intel Xeon Haswell-E · 4. Empirical Results (Stages 0–3, 100% Reconciled With Modul · 5. Production Recommendations for 2-Core Xeon Haswell-EP / 7
- **docs/research/BCIR_LITTLEBIT_SUB1BIT_STUDY_2026-11-22.md** (507L): 0. Executive Verdict: Six Empirical Laws · 1. Native C Engine, Reproducible Bundle & 3-Gate Verificatio · 2. Analytical Bounds: Scale Floor, Total-Model BPW & KV-Cach · 3. Spectral Break-Even & Joint-ITQ Conditioning Audit · 4. Sub-1-Bit Accuracy Frontier & Exact-Circuit Stress Test · 5. Controlled Ablation Matrix (`BCIR-wide512` 6.165M GQA 4:1 · 6. Bare-Metal C Inference & QAT Training Overhead · 7. BCIR Integration Decision & `COMP-1` Proposal · 8. Primary References
- **docs/research/BCIR_MEMORY_ABLATION_4P8M_REPORT_2026-12-16.md** (566L): Verdict per test · In one paragraph · Setup · Results (main track: 5 arms × 3 seeds, mean ± sd over seeds) · Results (continuity track: recall rows only, 9.8M tokens, se · How far to trust this · Substitutions · Follow-up runs (2026-12-20): shuffled records and a per-hop · Follow-up runs (2026-12-24): answer readout, lookup controls · What to run next
- **docs/research/BCIR_MODEL_ARCHITECTURE_ROADMAP_2026-11-21.md** (626L): 0. Six Structural Laws Established by the Training Archives · 1. Prerequisite Infrastructure: Pluggable Sequence-Mixer ABI · 2. Six Concrete Architecture Build Proposals · 3. Unified Architecture Qualification Ladder (`ARCH-GATE`) · 4. Phased Build Sequence · 5. Primary Technical References · 6. 2026-12-01 400M Precision & Hybrid Architecture Update (` · 7. 2026-12-02 600M Native C/C++23, ASN.1, WY `GDN-2` & 3-Tie
- **docs/research/BCIR_MPA_MULTIPLE_PRECISION_ARCHITECTURE_REPORT_2026-12-10.md** (330L): 1. Architecture Summary (`L1–L5` & `MPA-0..MPA-7`) · 2. Host Environment & Measurement Protocol · 3. Empirical Results (`MPA-1` through `MPA-8`) · 4. Architectural Recommendations & Next Milestones
- **docs/research/BCIR_N6_INCREMENTAL_ENGINE_GO_STOP_2026-11-21.md** (80L): 1. The question · 2. The evidence · 3. The decision · 4. What reopens it (GO when any holds) · 5. What GO will contain
- **docs/research/BCIR_N8_NATIVE_LOWERING_GO_STOP_2026-11-21.md** (71L): 1. The question · 2. The evidence · 3. The decision · 4. What reopens it (GO when any holds) · 5. What GO will contain
- **docs/research/BCIR_NATIVE_BACKEND_FEASIBILITY.md** (217L): 1. What "native backend" means here · 2. Current state — the codegen spectrum BCIR already populat · 3. What a *general* native backend requires (and why it is e · 4. The gate, restated and assessed (status: all GO criteria · 5. The candidate bounded targets, priced and ranked · 6. Development roadmap (executed ONLY if the gate opens for · 7. What to do *now* (and how it de-risks any future native w · 8. Bottom line
- **docs/research/BCIR_NATIVE_PORT_AUDIT_2026-11-09.md** (281L): 0. The answers · 1. Method and the baseline · 2. What is already native, including what the inventory miss · 3. The components that should be native and are not · 4. C or C++ for K_BCIR, and whether to grow C++ · 5. The order · 6. Threats to this audit
- **docs/research/BCIR_NATIVE_TRAINING_PERFORMANCE_2026-10-11.md** (707L): 0. The answer · 1. The 2026-10-10 assessment, reviewed · 2. What changed · 3. Kernels, before and after · 4. The training step, before and after · 5. A 9.84M-parameter decoder trained on BCIR and on PyTorch · 6. The 2026-10-10 harness on this host, before and after · 7. What remains · 8. Reproduction and validation
- **docs/research/BCIR_NDT_MEASURE_2026-10-12.md** (2534L): 0. The answer · 1. Identity: the state is the state, at every thread count a · 2. Kernels · 3. The step, by kernel · 4. The 1,000-step language-model run · 5. Reading, against the roadmap's budget · 6. Reproduce · 7. The blocked contract, and OpenBLAS as an admitted provide · 8. The kernel at the provider's rate (NDT-BLOCK) · 9. The reductions on the pool (NDT-REDUCE) · 10. The two VJPs of a linear as one job (NDT-SCHED-0) · 11. Where the rest of the step went (NDT-SCAN) · 12. The update's first pass, the attention's products and th
- **docs/research/BCIR_NUMERICAL_CONTRACT_AND_PRECISION_PROPAGATION_2026-11-23.md** (192L): Decision · Correct numerical semantics (P1/P2) · Backward requirements: the deliberately narrow proof scope ( · OCP MX (P1) · Stochastic rounding and residual feedback (P3/P5) · Qualification boundaries (P4/P5/P6) · Adoption sequence
- **docs/research/BCIR_OT_BG_LEDGER.md** (251L): 0. The answer · 1. What runs, and how a gate reads it · 2. The sixteen on this host · 3. The eight gates · 4. The measured experiments · 5. What moves each gate next · 6. The rules this follows (the proposal's section 10)
- **docs/research/BCIR_PR816_PERFORMANCE_RERUN_2026-10-13.md** (441L): Revisions, host and controls · GEMplus, StreamPack and ASN.1 · BPE: a large encoding gain with a memory tradeoff · Decoder timing and quality · Recommended next updates · Reproduction and validation
- **docs/research/BCIR_SECURITY_AUDIT_2026-08-12.md** (173L): 1. The two failure classes · 2. Class A — canonical-byte defects · 3. Class B — vacuous checks · 4. The one finding left half-closed · 5. Not reproduced · 6. Verification · 7. Recommended next
- **docs/research/BCIR_SECURITY_AUDIT_2026-08-12b.md** (169L): 1. What the previous pass handed this one · 2. Confirmed and fixed · 3. Investigated and cleared · 4. Swept clean · 5. Verification · 6. What remains open
- **docs/research/BCIR_SECURITY_RED_TEAM_AUDIT_2026-07-15.md** (193L): Executive verdict · Method and safety boundary · Observed environment and exploitability · Confirmed findings and fixes · Copy Fail, Dirty Frag, and local-escalation analogues · Investigated and closed as non-exploitable in the current en · Dependency and CI disposition · Validation record · Residual risk and required follow-up
- **docs/research/BCIR_SECURITY_THREAT_MODEL.md** (143L): Security objective · System and trust boundaries · Assets · Attacker capabilities · Security invariants · Principal abuse paths · Future driver/UAPI requirements · Accepted residual risk
- **docs/research/BCIR_SYSTEM_ANALYSIS_2026-09-03.md** (531L): 1. Executive summary · 2. What the system is, by the numbers · 3. Evidence: what was executed on this host · 4. Architecture assessment by subsystem · 5. History and process review · 6. Documentation audit: drift and inconsistencies found · 7. Code-quality observations · 8. Risks, ranked · 9. Recommended next development steps · 10. Reproducing the toolchains on a network-restricted host · Appendix A. Reading map used for this report
- **docs/research/BCIR_SYSTEM_REPORT_2026-08-10.md** (3202L): 1. Provenance and scope · 2. What BCIR is · 3. Authority hierarchy · 3.1 Normative language and law rail · 3.2 Python executable conformance oracle · 3.3 Freestanding and hosted C · 3.4 C++ adapter layer · 3.5 Educational rail · 3.6 Research rail · 4. Mechanical repository inventory · 5. End-to-end architecture · 5.1 Stable embeddable facade · 5.2 Concrete fresh example
- **docs/research/BCIR_TMSAO_ARCHITECTURE_AND_PERFORMANCE_REPORT.md** (942L): 1. Executive answer · 2. What “TMSAO” can and cannot mean · 3. Audit method and limitations · 4. Current architecture: what is genuinely strong · 5. Full operational and data-structure performance · 6. Exact differentials: where the current optimizer is not o · 7. Native measurement validity finding · 8. Is a DAG the right fallback? · 9. Is tropical min-plus the master algorithm? · 10. What current state-of-the-art systems add · 11. Proposed GEM+ / K_BCIR architecture · 12. Prioritized implementation program · 13. Decisions
- **docs/research/BCIR_TMSAO_ASN1_JSON_DRIVER_PROPOSAL.md** (974L): 1. Executive verdict · 2. Operational definition of TMSAO · 3. Source-backed state at PR #739 · 4. GEM+: the canonical architecture · 5. Solver portfolio and lower-bound stack · 6. Scaling, scheduling, and memory program · 7. ASN.1 through PR #739 and its GEM+ role · 8. Python-to-C++ migration roadmap · 9. Hardware profiles and the native measurement rig · 10. API, database, service, and IPC architecture · 11. Driver, kernel, FPGA, and SASOS implications · 12. Prioritized implementation program · 13. Risk register and decision rules
- **docs/research/BCIR_TRACK1B_MASKED_RAG_AND_SLM5_DISTILL_REPORT_2026-12-22.md** (181L): 1. Scope & Motivation · 2. Executive Gate Verdict & Pre-`prealign` Scorecard · 3. Single Frozen C11 Engine & Analytical Gradcheck (`track1b · 4. Stage 1B-A — Answer-Span-Masked Retrieval SFT Across 11 C · 5. Stage 1B-B — SLM-5 Relational-Gram Distillation (`UNICODE · 6. Recommended Next Prerequisite Before Staged `prealign`
- **docs/research/BCIR_TRACK1_SLM2_5_AUTHORIZED_LOOKUP_REPORT_2026-12-20.md** (159L): 1. Scope & Motivation · 2. Executive Gate Verdict · 3. Stage 1 — SLM-2..5 Conformance, Sharded Q15 Parity, and R · 4. Stage 2A — Zero-Shot Frozen PR #243 Checkpoints (All 9 R1 · 5. Stage 2B — Matched Retrieval-Conditioned Continuation Acr · 6. SLM-5 Frozen `BCIRQ8` `UNICODE_TABLE` Lookup & Balanced 6 · 7. Next Actionable Prerequisites Before Staged `prealign`
- **docs/research/BCIR_TRAINING_ACCELERATION_ROADMAP.md** (509L): 0. The answer · 1. Where a step's time goes · 2. The ceilings, and the budget they leave · 3. The ladder · 4. The protocol: test, evaluate, update, retest, reevaluate · 5. The one-way corpus law · 6. What this ladder will not claim
- **docs/research/BCIR_TRAINING_STRATEGY_AND_OPTIMIZATION_ROADMAP_2026-11-21.md** (614L): Part A. Training Strategy & Optimization Hygiene (`TRAIN-OPT · Part B. Native C Kernel, Memory & Hardware-Efficiency Optimi · Part C. Formalizing Weight-Space Engineering & Circuit Compi · Part D. Post-Training Sub-1-Bit Compression & Deployment Gui · Part E. BCIR Precision Policy v0.1 (`P1–P6`) & Controlled Pr · Priority Execution Matrix · 2026-12-01 Empirical Precision Calibration (`BCIR-FP` 400M, · 2026-12-02 600M Tokens/Second Optimization Ladder (`BCIR-Opt
- **docs/research/BCIR_TRITON_COMPARATIVE_ANALYSIS.md** (499L): 1. Evidence boundary and version pins · 2. Where optimization happens · 3. The differences that matter beyond vendor support · 4. What has changed on the BCIR side · 5. Comparison dimensions that remain unmeasured · 6. Executed pilot: native C vs experimental Triton-CPU · 7. What the pilot suggests, and what to improve · 8. Integration blueprint: make the two optimization levels c · 9. Prioritized work, with acceptance evidence · 10. Deferred full-training protocol · Sources and implementation anchors
- **docs/research/BCIR_TRITON_PYTORCH_ARCHITECTURE_2026-10-19.md** (528L): 1. Evidence, versions and scope · 2. Compare the actual optimization layers · 3. How advanced is Triton's MLIR implementation compared wit · 4. What PyTorch does instead of a mandatory MLIR middle laye · 5. Advantages and limits of Triton's MLIR-heavy approach · 6. Drivers, protection boundaries and hardware intimacy · 7. What the small-workload speedups imply about TMSAO · 8. Current directions and what they suggest for BCIR · 9. A gateable architectural update blueprint · 10. Make competitive assessment continuous and diagnostic · Sources and implementation anchors
- **docs/research/BCIR_UC8B_SLM_VS_OPT_COMPARATIVE_REPORT_2026-12-20.md** (546L): 1. Executive Summary & Experimental Provenance · 2. Stage 0: Compiled Native UC-8b Kernel Performance & Dual- · 3. Experimental Matrix: 6 Matched-Parameter Arms (`SLM_ROADM · 4. Stage 1 (`R0 ~0.75M`): Associative Recall vs 4-Layer Zero · 5. Stage 2 (`R1 ~5.4M`): Equal-Raw-Byte 6-Arm Bake-Off, Fixe · 6. Stage 3 (`R2 ~13.0M`): Scale-Up Confirmation (3 Flagship · 7. Cross-Examination with Independent B1 × UC-8b SLM-1 Study · 8. Multi-Axis Trade-Off Matrix & Updated Next-Phase Experime
- **docs/research/BCIR_UNICODE_NATIVE_UC8.md** (259L): Build and reproduce · Coverage of the merged slices · Binding and training · Host measurements · Interface and hardware follow-ups · SLM-1 handoff after merge
- **docs/research/CLANG_COMPARISON.md** (98L): The fair frame · Results · Where we WIN · Where we MATCH · Where we LOSE (honest) · Bottom line
- **docs/research/measurements/2026-10-19/triton-cpu/README.md** (101L): Reproduce · Protocol and limits
- **docs/research/measurements/2026-12-24/ham-isa-bench/SUMMARY_TABLES.md** (552L)
- **docs/security/DEPENDENCY_AUDIT_2026-09-03.md** (233L): 1. Verdict · 2. Inventory and currency · 3. The advisory scan — method and result · 4. What the rail enforces from this slice on · 5. What this audit does not cover · 6. Recommendations
- **docs/security/DEPENDENCY_AUDIT_2026-09-04.md** (289L): 1. Verdict · 2. Scope and method · 3. Inventory · 4. Advisory results · 5. Findings and dispositions · 6. Changes landed with this audit · 7. Reproduction
- **docs/security/TLS13_REVIEW_PACKET.md** (656L): 1. What is asked, and what a verdict would change · 2. Scope and entry points · 3. How to run every gate that holds it · 4. What it has been held to so far · 5. What has not been done · 6. The requirement table · 7. What this trace found · 8. Open questions for a reviewer · 9. How section 6 was made
- **docs/security/laws.md** (2413L): The harvest protocol · The staleness rule (declared, not discretionary) · The laws · Campaign classification summary
